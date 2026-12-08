"""End-to-end engine tests. Live-mode tests use NO credentials (local tools only) or a mock HTTP transport
(clearly labelled fault injection); nothing reaches Google."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import intent, learning, providers, routing, storage
from backend.app.execution import Execution
from backend.app.schemas import Budget, Node, Plan, Request


async def run(prompt, mode="live", **kw):
    e = Execution(Request(prompt=prompt, mode=mode, **kw))
    await e.run()
    return e.trace


# ------------------------------------------------------------------ offline deterministic (no models configured)
@pytest.mark.parametrize("prompt,expected", [
    ("Calculate 12*13.", "156"), ("Calculate 240/8+15.", "45"), ("Calculate (25+15)*4.", "160"),
    ("Calculate seven squared plus three cubed.", "76"), ("What is 15% of 2,500?", "375"), ("Calculate the square root of 144.", "12"),
    ("Convert 5 km to m.", "5,000 m"), ("Convert 2.5 kg to grams.", "2,500 g"), ("Convert 25°C to Fahrenheit.", "77 °F"),
    ("Convert 72 km/h to m/s.", "20 m/s"), ("Convert 3 hours to minutes.", "180 min"),
])
async def test_offline_local_routes(prompt, expected):
    t = await run(prompt)
    assert t["status"] == "completed", t["termination"]
    assert expected in t["answer"]
    assert t["provider_attempts"] == 0 and t["model_calls"] == 0 and t["tool_calls"] >= 1
    assert t["plans"][0]["id"] == "local-deterministic"
    assert t["confidence"]["status"] == "deterministically_verified" and t["confidence"]["score"] >= 0.85
    assert t["cost"] == 0.0 and "zero external" in t["cost_status"]


async def test_compound_interest_offline():
    t = await run("Calculate the compound interest on ₹50,000 at an annual interest rate of 8% for five years, compounded annually.")
    assert t["status"] == "completed"
    assert "₹23,466.40" in t["answer"] and "₹73,466.40" in t["answer"]
    assert t["analysis"]["intent"] == "compound_interest"


async def test_conversion_never_routes_to_compound_interest():
    t = await run("Convert 5 km to m")
    assert t["analysis"]["intent"] == "unit_conversion"
    assert "principal" not in t["answer"].lower()


async def test_missing_rate_asks_for_clarification():
    t = await run("Calculate compound interest on ₹50,000 for 5 years")
    assert t["status"] == "needs_clarification" and "annual interest rate" in t["answer"]
    assert t["escalations"] == 0


async def test_divide_by_zero():
    t = await run("Divide 50 by zero.")
    assert t["status"] == "completed" and "undefined" in t["answer"].lower()


async def test_multi_tool_parallel():
    t = await run("Convert 5 km to m and calculate 12*13")
    assert t["analysis"]["intent"] == "multi_tool" and "5,000 m" in t["answer"] and "156" in t["answer"]
    assert t["tool_calls"] == 2


async def test_document_calculation_offline(policy_doc):
    t = await run("According to the company policy, calculate the total annual certification reimbursement for 37 employees. Cite the source and verify the calculation.",
                  document_ids=[policy_doc])
    assert t["status"] == "completed"
    assert "6,84,500" in t["answer"] and "[sample_company_policy.txt, Learning and Development]" in t["answer"]
    assert [n["operation"] for n in t["plans"][0]["nodes"]][:3] == ["retrieve", "extract_evidence", "compute_evidence"]
    assert t["provider_attempts"] == 0


@pytest.mark.parametrize("q,needle", [
    ("According to the company policy, what is the probation period?", "90 days"),
    ("According to the company policy, how many days of annual paid leave?", "24 days"),
    ("According to the company policy, how many remote work days per month?", "12 days"),
    ("What is the internal demonstration project codename in the policy?", "SilverOrbit-729"),
    ("According to the policy, is multi-factor authentication mandatory?", "mandatory"),
    ("According to the company policy, what is the policy ID?", "NR-2026-47"),
    ("According to the policy, what is the annual employee training allowance?", "25,000"),
])
async def test_document_facts(policy_doc, q, needle):
    t = await run(q, document_ids=[policy_doc])
    assert t["status"] == "uncertain" and needle in t["answer"]
    assert not t["confidence"]["meets_requirement"] and t["confidence"]["score"] is None
    assert t["confidence"]["verified"]  # source support is distinct from a calibrated 95% probability
    assert "[sample_company_policy.txt" in t["answer"]
    assert "p. 1" not in t["answer"]


async def test_absent_fact(policy_doc):
    t = await run("According to the company policy, what is the CEO's name?", document_ids=[policy_doc])
    assert t["status"] == "uncertain" and "does not contain" in t["answer"]
    assert not t["confidence"]["verified"]


async def test_csv_route():
    raw = open("datasets/samples/sample_sales.csv", "rb").read()
    with storage.db() as c:
        c.execute("INSERT INTO attachments(id,name,mime,payload) VALUES('csv1','sample_sales.csv','text/csv',?)", (raw,))
    t = await run("What is the total sales, the average, and which month is highest?", attachment_ids=["csv1"])
    assert t["status"] == "completed"
    for s in ("90,000", "18,000", "May"):
        assert s in t["answer"]
    assert t["provider_attempts"] == 0


async def test_factual_without_models_gives_specific_rejections():
    t = await run("What is the capital of Japan?")
    assert t["status"] == "no_feasible_route"
    assert "GEMINI_LIGHT_MODEL not configured" in t["termination"]


# ------------------------------------------------------------------ classification
@pytest.mark.parametrize("prompt,intent_", [
    ("Calculate 12*13", "arithmetic"), ("Convert 5 km to m", "unit_conversion"),
    ("Calculate compound interest on ₹50,000 at 8% for five years", "compound_interest"),
    ("What is the capital of Japan?", "factual"), ("Write a Python function to reverse a linked list", "coding"),
    ("Explain the differences between TCP and UDP", "explanation"), ("mean of 3, 5, 7", "statistics"), ("Solve 3x - 4 = 11", "algebra"),
    ("what dose of insulin should I take?", "high_risk"), ("What is today's weather in Delhi?", "unsupported_current"),
])
def test_classification(prompt, intent_):
    assert intent.classify(prompt)["intent"] == intent_


def test_complexity_not_length_only():
    short_hard = intent.classify("Design a fault-tolerant architecture and justify the trade-offs.")
    long_easy = intent.classify("Please, if you would be so kind, could you calculate for me the value of 12 multiplied by 13 thank you very much")
    assert short_hard["score"] > long_easy["score"]
    assert long_easy["intent"] == "arithmetic"


# ------------------------------------------------------------------ planner
def test_dag_validation():
    with pytest.raises(ValidationError):
        Plan(id="x", score=0, predicted_latency_ms=0, expected_quality=0, rationale="",
             nodes=[Node(id="a", component="x", operation="x", dependencies=["b"]), Node(id="b", component="x", operation="x", dependencies=["a"])])


def test_profiles_change_tradeoffs_for_open_ended():
    picks = {}
    for prof in ("economy", "accuracy", "speed"):
        r = Request(prompt="Explain the differences between TCP and UDP, including reliability and ordering", mode="sandbox", profile=prof)
        p, _ = routing.plan(r, intent.classify(r.prompt))
        picks[prof] = p.id
    assert picks["economy"].startswith("llm:light") or picks["economy"].startswith("llm:medium")
    assert "verify" in picks["accuracy"] or picks["accuracy"].startswith("llm:advanced")
    assert picks["economy"] != picks["accuracy"]


def test_all_profiles_choose_local_calculator():
    for prof in ("auto", "economy", "speed", "accuracy"):
        r = Request(prompt="Calculate 12*13", mode="sandbox", profile=prof)
        assert routing.plan(r, intent.classify(r.prompt))[0].id == "local-deterministic"


def test_disabled_tool_affects_routing():
    storage.set_config("disabled", ["calculator"])
    r = Request(prompt="Calculate 12*13", mode="live")
    with pytest.raises(routing.NoFeasibleRoute, match="calculator unavailable"):
        routing.plan(r, intent.classify(r.prompt))


def test_monetary_cap_without_pricing(live_models, monkeypatch):
    monkeypatch.setattr(providers, "pricing_table", lambda: {})
    r = Request(prompt="Explain recursion", mode="live", budget=Budget(max_cost=0.01))
    with pytest.raises(routing.NoFeasibleRoute, match="monetary cap"):
        routing.plan(r, intent.classify(r.prompt))
    blank = Request(prompt="Explain recursion", mode="live")
    assert routing.plan(blank, intent.classify(blank.prompt))[0]


def test_blank_cap_allows_local_and_zero_model_budget():
    r = Request(prompt="Convert 5 km to m", mode="live", budget=Budget(model_calls=0, max_cost=0))
    assert routing.plan(r, intent.classify(r.prompt))[0].model_calls == 0


def test_shared_verifier_prefers_different_model(live_models):
    r = Request(prompt="Design a scalable architecture for a payment service and justify trade-offs", mode="live", profile="accuracy")
    p, alts = routing.plan(r, intent.classify(r.prompt))
    vnodes = [n for n in p.nodes if n.operation == "verify_model"]
    syn = next(n for n in p.nodes if n.operation == "synthesize")
    if vnodes:
        assert vnodes[0].model != syn.model


# ------------------------------------------------------------------ sandbox escalation & budgets (labelled simulations)
async def test_sandbox_verification_failure_escalates():
    t = await run("Explain the differences between TCP and UDP in depth", mode="sandbox", profile="accuracy", fault="verification_failure")
    assert t["escalations"] >= 1
    log = t["escalation_log"][0]
    assert log["failure_category"] == "failed_verification" and log["revised_route"] != log["original_route"]


async def test_sandbox_invalid_tool_args_recovers_via_llm_extraction():
    t = await run("Calculate 12*13", mode="sandbox", fault="invalid_tool_args")
    assert t["escalations"] == 1 and t["escalation_log"][0]["failure_category"] == "invalid_tool_parameters"
    assert t["plans"][1]["id"].startswith("llm-extract")


async def test_sandbox_429_fails_over():
    t = await run("What is the capital of Japan?", mode="sandbox", fault="http_429")
    assert t["escalations"] == 2 and t["escalation_log"][0]["failure_category"] == "provider_rate_limit_minute"
    assert t["escalation_log"][1]["failure_category"] == "low_confidence"
    assert t["status"] == "uncertain" and not t["confidence"]["meets_requirement"]


async def test_model_call_budget_exhaustion():
    t = await run("What is the capital of Japan?", mode="sandbox", budget=Budget(model_calls=0))
    assert t["status"] == "no_feasible_route" and "model calls" in t["termination"]


async def test_fault_injection_is_sandbox_only():
    with pytest.raises(ValidationError):
        Request(prompt="x", mode="live", fault="http_429")


# ------------------------------------------------------------------ live provider path with mock transport (fault injection)
def mock_gemini(handler):
    providers.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


def ok_body(text, p=12, c=5):
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": p, "candidatesTokenCount": c, "totalTokenCount": p + c}}


async def test_live_factual_uses_light_model_and_prices(live_models):
    seen = []

    def h(req):
        seen.append(req.url.path)
        return httpx.Response(200, json=ok_body("Tokyo is the capital of Japan."))
    mock_gemini(h)
    t = await run("What is the capital of Japan?", budget=Budget(escalations=0))
    assert t["status"] == "uncertain" and "Tokyo" in t["answer"]
    assert t["confidence"]["score"] is None and not t["confidence"]["meets_requirement"]
    assert "gemini-3.1-flash-lite" in seen[0]
    assert t["tokens"] == 17 and t["cost"] == pytest.approx((12 * 0.25 + 5 * 1.5) / 1e6)


async def test_live_daily_quota_429_fails_over_and_cools_down(live_models):
    calls = []

    def h(req):
        calls.append(req.url.path)
        if "gemini-3.6-flash" in req.url.path:
            return httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "40s"}]}})
        return httpx.Response(200, json=ok_body('{"supported": true, "contradiction": false, "reason": "ok"}' if "verif" in req.content.decode().lower() and False else "A careful analysis: causes, diagnostics, limitations."))
    mock_gemini(h)
    t = await run("A cloud application has rising latency despite lower traffic. Analyze possible causes, propose diagnostic steps and explain limitations.",
                  profile="accuracy")
    st = providers.state("gemini-3.6-flash")
    assert st["status"] == "exhausted" and st["cooldown_until"] > 0
    assert sum("gemini-3.6-flash" in c for c in calls) == 1, "exhausted daily quota must not be retried"
    assert t["escalations"] >= 1 and t["escalation_log"][0]["failure_category"] == "provider_quota_daily"
    ok, why = providers.availability("gemini-3.6-flash")
    assert not ok and "cool" in why


async def test_live_retry_counts_against_budget(live_models):
    n = {"i": 0}

    def h(req):
        n["i"] += 1
        return httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}})
    mock_gemini(h)
    t = await run("What is the capital of Japan?", budget=Budget(model_calls=2, escalations=0, seconds=20))
    assert t["provider_attempts"] <= 2 and n["i"] <= 2
    assert t["status"] in ("failed", "stopped", "uncertain")


def test_classify_http_variants():
    assert providers.classify_http(401, {"error": {"status": "UNAUTHENTICATED"}})[0] == "auth"
    assert providers.classify_http(404, {})[0] == "model_not_found"
    assert providers.classify_http(429, {"error": {"details": [{"@type": "x.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}]}]}})[0] == "rate_limit_minute"
    assert providers.classify_http(503, {})[0] == "server_temporary"


def test_key_change_invalidates_state(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "key-one")
    providers.reload_env()
    providers.state("m")["status"] = "exhausted"
    monkeypatch.setattr(providers, "ENV_FILE", providers.ENV_FILE.parent / "nonexistent.env")
    monkeypatch.setenv("GEMINI_API_KEY", "key-two")
    r = providers.reload_env()
    assert r["changed"] and "m" not in providers.STATE


def test_secrets_redacted_in_traces():
    storage.save_trace({"id": "x", "mode": "live", "prompt": "my key " + "AIza" + "SyA1234567890abcdefghijklmnop"})
    assert "AIza" not in json.dumps(storage.trace("x"))


# ------------------------------------------------------------------ API
def test_api_endpoints(policy_doc):
    from backend.app.main import app
    with TestClient(app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        reg = c.get("/api/registry").json()
        assert len(reg) == 9 and all(r["available"] for r in reg if r["kind"] == "tool")
        assert not {"object_detector", "image_ocr"} & {r["id"] for r in reg}
        assert c.post("/api/registry/calculator/test").json()["ok"]
        st = c.get("/api/providers/status").json()
        assert "GEMINI_API_KEY" not in json.dumps(st) or st["key_configured"] is False
        r = c.post("/api/runs", json={"prompt": "Convert 5 km to m", "mode": "live"}).json()
        body = "".join(c.get(f"/api/runs/{r['id']}/events").iter_text())
        assert '"event": "done"' in body
        assert c.get(f"/api/runs/{r['id']}").json()["status"] == "completed"
        assert c.get("/api/metrics?mode=live").json()["local_only"] >= 1
        assert c.patch("/api/settings", json={"threshold": 0.9}).json()["threshold"] == 0.9
        assert c.patch("/api/settings", json={"threshold": 5}).status_code == 422
        assert c.delete("/api/learning?mode=live").status_code == 400
        hits = c.post("/api/retrieve", json={"query": "probation period", "ids": [policy_doc]}).json()
        assert hits[0]["chunk_id"] and hits[0]["page"] == 1 and "retrieval_ms" in hits[0]
        assert c.delete(f"/api/documents/{policy_doc}").json()["ok"]
        assert c.post("/api/retrieve", json={"query": "probation", "ids": [policy_doc]}).status_code == 400
        up = c.post("/api/uploads", files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
        assert up.status_code == 400
        assert c.get("/api/intent-model").json()["loaded"]


def test_settings_persist():
    from backend.app.main import app
    with TestClient(app) as c:
        c.patch("/api/settings", json={"profile": "economy", "model_calls": 4})
    with TestClient(app) as c:
        s = c.get("/api/settings").json()
        assert s["profile"] == "economy" and s["model_calls"] == 4


# ------------------------------------------------------------------ learning pipeline (sandbox labelled)
async def test_collect_fit_evaluate_sandbox():
    r = await learning.collect("sandbox")
    assert r["rows"] and r["mode"] == "sandbox"
    p = learning.fit("sandbox")
    assert p["mode"] == "sandbox" and p["training_samples"] >= 10 and "SANDBOX" in " ".join(p["limitations"])
    ev = learning.evaluate("sandbox")
    assert ev["cases"] > 0 and "policy" in ev["results"]
    assert storage.config("router_policy_v3:live") is None


async def test_fixed_baseline_never_escalates():
    t = await run("Calculate 12*13", mode="sandbox", baseline="fixed_medium")
    assert t["escalations"] == 0 and t["provider_attempts"] == 1 and t["plans"][0]["id"] == "fixed_medium"


async def test_adaptive_learning_setting_disables_observations():
    storage.set_config("settings", {"adaptive_learning": False})
    await run("Calculate 2+2")
    assert storage.observations("live") == []
    storage.set_config("settings", {"adaptive_learning": True})
    await run("Calculate 2+2")
    assert len(storage.observations("live")) == 1
