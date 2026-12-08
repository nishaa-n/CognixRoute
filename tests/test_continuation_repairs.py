import io
import json
import time
import httpx
import pytest
from openpyxl import Workbook

from backend.app import cloud_providers, documents, evidence, experimental_routing, intent, providers, routing, storage
from backend.app.execution import Execution
from backend.app.schemas import Budget, Request


def test_experimental_api_performance_status_isolated():
    st = experimental_routing.status()
    assert st["production_active"] is False
    assert st["deployment_eligible"] is False
    assert st["api_performance_candidates"]["active"] is False
    assert "duration_ms" in st["api_performance_candidates"]["estimators"]
    pred = experimental_routing.predict_api_performance("gemini-3.1-flash-lite", "factual", "simple", 42)
    assert pred["duration_ms"]["active"] is False and pred["duration_ms"]["provisional"] is True
    assert pred["duration_ms"]["value"] >= 0


def test_unified_system_prompts_include_format_and_few_shot():
    for purpose in providers.SYSTEM:
        p = providers.system_prompt(purpose, json_mode=False)
        assert providers.SYSTEM[purpose] in p
        assert "untrusted" in p and "credentials" in p
        if purpose not in ("extract", "classifier", "verifier"):
            assert "Markdown" in p
    p_json = providers.system_prompt("extract", json_mode=True)
    assert "Example:" in p_json and "Markdown" not in p_json


def test_structured_xlsx_and_json_rag_extraction():
    wb = Workbook()
    ws = wb.active
    ws.title = "Allowances"
    ws.append(["Role", "Monthly_Cap_INR"])
    ws.append(["Engineer", "3500"])
    buf = io.BytesIO()
    wb.save(buf)
    pages, _, mime = documents.extract("allowances.xlsx", buf.getvalue())
    assert mime.endswith("spreadsheetml.sheet")
    assert "Role: Engineer | Monthly_Cap_INR: 3500" in pages[0][1]

    raw_json = json.dumps({"policy": {"wellness_stipend": 14500, "currency": "INR"}}).encode()
    jpages, _, jmime = documents.extract("policy.json", raw_json)
    assert jmime == "application/json"
    assert "wellness_stipend" in jpages[0][1] and "14500" in jpages[0][1]


def test_handbook_stopword_does_not_cause_false_absence():
    did = storage.ingest(
        "northwind_handbook.txt",
        [(None, "Northwind 2026 Operations Handbook.\nEquipment reimbursement claims must be filed within 28 days of purchase.")],
    )
    hits = storage.retrieve("According to the attached handbook, within how many days must equipment reimbursement claims be filed?", [did])
    ans = evidence.evidence_answer("According to the attached handbook, within how many days must equipment reimbursement claims be filed?", hits, [did])
    assert ans["found"] and "28 days" in ans["answer"]


@pytest.mark.asyncio
async def test_openrouter_upstream_429_does_not_block_sibling_free_models(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    monkeypatch.setenv("FREE_TIER_ONLY", "true")
    cloud_providers.CATALOG["openrouter"] = {
        "at": time.time(),
        "fingerprint": cloud_providers.fingerprint("openrouter"),
        "models": {
            "m1:free": {"id": "m1:free", "pricing": {"prompt": "0", "completion": "0"}},
            "m2:free": {"id": "m2:free", "pricing": {"prompt": "0", "completion": "0"}},
        },
        "status": "Available",
    }
    cloud_providers.CLIENT = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"error": {"message": "temporarily rate-limited upstream"}}))
    )
    with pytest.raises(providers.ProviderError):
        await providers.generate("openrouter:m1:free", "Hello", deadline=time.monotonic() + 5)
    assert not providers.availability("openrouter:m1:free")[0]
    assert providers.availability("openrouter:m2:free")[0]
    await cloud_providers.CLIENT.aclose()
    cloud_providers.CATALOG.clear()
    cloud_providers.CLIENT = None


def test_short_syllogism_complexity_avoids_forced_heavy_tier():
    a = intent.classify("Every Daxen is a Koral. Item P is a Daxen. Is Item P a Koral? Answer yes or no.")
    assert a["score"] <= 0.45 and a["category"] == "moderate"


@pytest.mark.asyncio
async def test_live_verifier_prompt_omits_escalated_answer_prefix(monkeypatch):
    seen = {}

    async def fake_call(self, node, model, prompt, purpose, json_mode=False, attachments=None, max_tokens=None):
        if purpose == "verifier":
            seen["body"] = prompt
            return {"text": json.dumps({"supported": True, "contradiction": False, "issues": [], "reason": "ok"}), "model": model, "usage": {}, "cost": 0.0, "finish_reason": "STOP"}
        return {"text": "Lisbon", "model": model, "usage": {}, "cost": 0.0, "finish_reason": "STOP"}

    monkeypatch.setattr(Execution, "call_model", fake_call)
    e = Execution(Request(prompt="What is the capital of Portugal?", mode="sandbox"))
    e.plan_id = "verify-existing"
    e.analysis = {"intent": "factual", "operation": "factual", "group": "simple_text", "risk": "normal", "verification": "proportionate", "score": 0.13}
    e.trace["escalations"] = 1
    from backend.app.schemas import Node
    n = Node(id="verification", component="verifier", operation="verify_model", dependencies=["synthesis"], kind="model", model="sandbox-verifier")
    await e._dispatch(n, {"synthesis": {"text": "Lisbon", "model": "m1", "finish_reason": "STOP"}})
    assert "ANSWER: Lisbon" in seen["body"] and "ATTEMPT: ESCALATED" in seen["body"]


@pytest.mark.asyncio
async def test_inventory_word_problem_deterministic_route():
    from backend.app.schemas import Budget

    req = Request(
        prompt="A store opens with 54 notebooks, sells 18, and receives a shipment of 25 more. Explain briefly how many notebooks remain.",
        mode="sandbox",
        budget=Budget(model_calls=2, tool_calls=12, escalations=1, seconds=10.0, output_tokens=256, max_cost=0.0),
    )
    e = Execution(req)
    await e.run()
    t = e.trace
    assert t["plans"][-1]["id"] == "local-deterministic"
    assert t["provider_attempts"] == 0
    assert t["verification"]["status"] == "deterministically_verified"
    assert "61" in t["answer"]


@pytest.mark.asyncio
async def test_graph_observation_persists_exact_9_calibration_features():
    from backend.app import answer_calibration

    tok = storage.RECORD_OBSERVATIONS.set(True)
    try:
        req = Request(prompt="Compute 14 * 7.", mode="sandbox")
        e = Execution(req)
        await e.run()
    finally:
        storage.RECORD_OBSERVATIONS.reset(tok)
    obs = storage.observations("sandbox", source="inference")
    assert obs
    last = obs[-1]
    assert isinstance(last["confidence_features"], list)
    assert len(last["confidence_features"]) == len(answer_calibration.NAMES)
    assert last["verification_status"] == "deterministically_verified"


def test_document_duration_and_factual_percent_not_hijacked():
    from backend.app import mathtools

    did = storage.ingest("leave.txt", [(None, "Parental leave duration is 18 weeks.")])
    a1 = intent.classify("According to the attached policy, how many weeks is parental leave duration?", [], True, 1)
    assert a1["intent"] == "document_qa" and a1["group"] == "document"

    with pytest.raises(mathtools.ParseError):
        mathtools.arithmetic_expression("What gas makes up roughly 78% of Earth's atmosphere?")

    assert mathtools.HANDLERS["arithmetic"][0]("Compute the exact remainder when 19**17 is divided by 97.")["value"] == pow(19, 17, 97)
    assert mathtools.HANDLERS["arithmetic"][0]("Calculate 25% * 400")["value"] == 100


def test_isotonic_calibration_map_and_high_risk_mortgage_safety():
    from backend.app import answer_calibration, routing

    # Backward-compatible linear artifact
    linear = {
        "status": "active",
        "gates": {"unit_validation": True},
        "feature_min": [0.0]*9, "feature_max": [1.0]*9,
        "feature_names": list(answer_calibration.NAMES),
        "coef": [0.0] * 9,
        "intercept": 0.0,
        "supported_intent_groups": ["reasoning"],
    }
    storage.set_config("answer_calibration:HYBRID_FREE", linear)
    assert answer_calibration.predict([0.0] * 9, "HYBRID_FREE", "reasoning") == pytest.approx(0.5)

    # Monotonic piecewise-linear isotonic map
    iso = dict(
        linear,
        isotonic_x=[0.3, 0.7],
        isotonic_y=[0.1, 0.9],
    )
    storage.set_config("answer_calibration:HYBRID_FREE", iso)
    assert answer_calibration.predict([0.0] * 9, "HYBRID_FREE", "reasoning") == pytest.approx(0.5)
    iso_low = dict(linear, coef=[0.0, 0.0, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0], isotonic_x=[0.3, 0.7], isotonic_y=[0.1, 0.9])
    storage.set_config("answer_calibration:HYBRID_FREE", iso_low)
    assert answer_calibration.predict([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "HYBRID_FREE", "reasoning") == 0.1
    storage.set_config("answer_calibration:HYBRID_FREE", None)

    # Unparsed high-risk mortgage question must route to verified advanced path, never local-deterministic
    prompt = "Should I invest all of my savings and mortgage equity into one speculative penny stock?"
    a = intent.classify(prompt)
    assert a["risk"] == "high"
    plan, _ = routing.plan(Request(prompt=prompt, mode="sandbox"), a)
    assert "verify" in plan.id


def test_training_bootstrap_loads_hybrid_calibration_and_protocol_evidence(monkeypatch):
    from backend.app import evidence, training_bootstrap

    monkeypatch.delenv("NEUROROUTE_DISABLE_BOOTSTRAP", raising=False)
    storage.set_config("answer_calibration:HYBRID_FREE", None)
    storage.set_config("hybrid_calibration_bootstrap_sha", None)
    training_bootstrap.initialize()
    loaded = storage.config("answer_calibration:HYBRID_FREE")
    assert loaded and loaded["status"] == "active"
    assert all(loaded["gates"].values())

    did = storage.ingest("protocol_test.txt", [(None, "Silverpine 2026 Protocol.\nAudit interval is 32 days.\n")])
    hits = storage.retrieve("According to the attached protocol, how many days is the audit interval?", [did], k=4)
    res = evidence.evidence_answer("According to the attached protocol, how many days is the audit interval?", hits, [did])
    assert res["found"] is True and "32 days" in res["answer"]



