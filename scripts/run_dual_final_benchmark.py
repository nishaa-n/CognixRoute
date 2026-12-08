"""Fresh 32-case balanced zero-leakage benchmark measuring Cold-Start vs Warm-Start in LOCAL_ONLY and HYBRID_FREE."""
import argparse
import asyncio
import hashlib
import json
import os
import statistics
import sys
import tempfile
import uuid
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def norm(s):
    return " ".join(str(s).casefold().split())


def make_pdf_bytes(title, author, body_lines):
    stream = "BT /F1 12 Tf 50 750 Td " + " T* ".join(f"({ln}) Tj" for ln in body_lines) + " ET"
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n{stream}\nendstream\nendobj\n".encode(),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"6 0 obj << /Title ({title}) /Author ({author}) >> endobj\n".encode(),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for o in objs:
        offsets.append(len(out))
        out.extend(o)
    xref = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(out)


def build_fresh_suite():
    policy_txt = (
        "Crestline 2026 Staff Manual.\n"
        "Annual dental allowance is INR 9200 per employee.\n"
        "Transit pass claims must be submitted within 21 days of purchase.\n"
        "Parental leave is 16 weeks.\n"
    )
    policy_pdf = make_pdf_bytes(
        "Apex Field Operations",
        "Audit Office",
        [
            "Apex Field Operations Standard.",
            "Lodging reimbursement cap is INR 3200 per night.",
            "Equipment inspections occur every 45 days.",
        ],
    )
    ops_csv = "Department,Output\nAlpha,140\nBeta,220\nGamma,360\nDelta,280\n"

    cases = [
        # 1. Arithmetic & Symbolic & Word-problem deterministic (5)
        {"id": "nf-arith-1", "category": "arithmetic", "prompt": "Compute (215 + 145) * 6.", "expected": {"type": "numeric", "value": 2160, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "nf-arith-2", "category": "arithmetic", "prompt": "Calculate sqrt(11025).", "expected": {"type": "numeric", "value": 105, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "nf-alg-1", "category": "algebra", "prompt": "Solve 6*x + 17 = 89.", "expected": {"type": "numeric", "value": 12, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "nf-sym-1", "category": "algebra", "prompt": "Differentiate 5*x**3 - 7*x with respect to x.", "expected": {"type": "text", "accept": ["15*x**2 - 7", "15x^2 - 7", "15 x^{2} - 7"]}, "expected_route": "local-deterministic"},
        {"id": "nf-word-1", "category": "arithmetic", "prompt": "A depot starts with 86 cartons, ships 29, and receives 17 more. How many cartons remain?", "expected": {"type": "numeric", "value": 74, "tolerance": 1e-6}, "expected_route": "local-deterministic"},

        # 2. Financial (3)
        {"id": "nf-fin-1", "category": "financial", "prompt": "Calculate simple interest on INR 16000 at 5% per year for 4 years.", "expected": {"type": "numeric", "value": 3200, "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "nf-fin-2", "category": "financial", "prompt": "An item costs INR 6200 plus 18% GST. Calculate its total price.", "expected": {"type": "numeric", "value": 7316, "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "nf-fin-3", "category": "financial", "prompt": "Bought for INR 500 and sold for INR 625. Calculate profit percentage.", "expected": {"type": "numeric", "value": 25, "unit": "%", "tolerance": 1e-4}, "expected_route": "local-deterministic"},

        # 3. Unit Conversion (3)
        {"id": "nf-conv-1", "category": "conversion", "prompt": "Convert 9.2 kilometers to meters.", "expected": {"type": "numeric", "value": 9200, "unit": "m", "unit_aliases": ["meters", "metres"], "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "nf-conv-2", "category": "conversion", "prompt": "Convert 50 Fahrenheit to Celsius.", "expected": {"type": "numeric", "value": 10, "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "nf-conv-3", "category": "conversion", "prompt": "Convert 3.5 hours to minutes.", "expected": {"type": "numeric", "value": 210, "unit": "min", "unit_aliases": ["minutes"], "tolerance": 1e-4}, "expected_route": "local-deterministic"},

        # 4. Statistics (2)
        {"id": "nf-stat-1", "category": "statistics", "prompt": "Find the median of [14, 24, 38, 62].", "expected": {"type": "numeric", "value": 31, "tolerance": 1e-5}, "expected_route": "local-deterministic"},
        {"id": "nf-stat-2", "category": "statistics", "prompt": "Calculate population variance of [6, 10, 12, 16].", "expected": {"type": "numeric", "value": 13, "tolerance": 1e-5}, "expected_route": "local-deterministic"},

        # 5. Calendar / Text / Literal Code (3)
        {"id": "nf-cal-1", "category": "date_time", "prompt": "What day of the week is 2026-12-10?", "expected": {"type": "text", "accept": ["Thursday"]}, "expected_route": "local-deterministic"},
        {"id": "nf-txt-1", "category": "text_processing", "prompt": 'Count the words in: "amber lantern glows across harbor"', "expected": {"type": "numeric", "value": 5, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "nf-code-lit", "category": "code_output", "prompt": "What does Python 3 output for print(len([3, 6, 9, 12]))?", "expected": {"type": "numeric", "value": 4, "tolerance": 1e-6}, "expected_route": "local-deterministic"},

        # 6. RAG Retrieval, Absent-fact & Calculation (5)
        {"id": "nf-doc-1", "category": "document_retrieval", "prompt": "According to the attached manual, within how many days must transit pass claims be submitted?", "expected": {"type": "numeric", "value": 21}, "doc_txt": ("crestline_manual.txt", policy_txt), "expected_route": "rag-local-extractive"},
        {"id": "nf-doc-2", "category": "document_retrieval", "prompt": "According to the attached PDF standard, how often do equipment inspections occur?", "expected": {"type": "numeric", "value": 45}, "doc_pdf": ("apex_field.pdf", policy_pdf), "expected_route": "rag-local-extractive"},
        {"id": "nf-doc-abs", "category": "document_retrieval", "prompt": "According to the attached manual, what is the tuition subsidy limit?", "expected": {"type": "absent", "reject": ["9200", "21", "16"]}, "doc_txt": ("crestline_manual.txt", policy_txt), "expected_route": "rag-local-extractive"},
        {"id": "nf-doc-calc-1", "category": "document_calculation", "prompt": "According to the attached manual, calculate the total annual dental allowance for 5 employees.", "expected": {"type": "numeric", "value": 46000}, "doc_txt": ("crestline_manual.txt", policy_txt), "expected_route": "rag-local-calc"},
        {"id": "nf-doc-calc-2", "category": "document_calculation", "prompt": "Using the attached PDF standard, compute the lodging reimbursement cap for 4 nights.", "expected": {"type": "numeric", "value": 12800}, "doc_pdf": ("apex_field.pdf", policy_pdf), "expected_route": "rag-local-calc"},

        # 7. CSV & Metadata (4)
        {"id": "nf-csv-1", "category": "csv", "prompt": "What is the total Output in the attached CSV?", "expected": {"type": "numeric", "value": 1000}, "csv": ("dept_output.csv", ops_csv), "expected_route": "local-csv"},
        {"id": "nf-csv-2", "category": "csv", "prompt": "Which Department has the highest Output in the attached CSV?", "expected": {"type": "text", "accept": ["Gamma"]}, "csv": ("dept_output.csv", ops_csv), "expected_route": "local-csv"},
        {"id": "nf-meta-1", "category": "metadata", "prompt": "Inspect the PDF metadata and state its author and page count.", "expected": {"type": "text", "accept": ["Audit Office"]}, "doc_pdf": ("apex_field.pdf", policy_pdf), "expected_route": "local-metadata"},
        {"id": "nf-meta-2", "category": "metadata", "prompt": "What are the file type and row count metadata of this CSV file?", "expected": {"type": "text", "accept": ["text/csv"]}, "csv": ("dept_output.csv", ops_csv), "expected_route": "local-metadata"},

        # 8. Open-ended Factual, Reasoning, Explanation, Coding (5)
        {"id": "nf-fact-1", "category": "factual", "prompt": "What does TLS stand for in internet security?", "expected": {"type": "text", "accept": ["transport layer security"]}, "expected_route": "llm:"},
        {"id": "nf-fact-2", "category": "factual", "prompt": "What is the capital city of Austria?", "expected": {"type": "text", "accept": ["Vienna"]}, "expected_route": "llm:"},
        {"id": "nf-reas-1", "category": "reasoning", "prompt": "Every Bramble is a Thistle. Specimen M is a Bramble. Is Specimen M a Thistle? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}, "expected_route": "llm:"},
        {"id": "nf-exp-1", "category": "explanation", "prompt": "Compare symmetric and asymmetric encryption briefly in three points covering keys, speed, and typical use.", "expected": {"type": "rubric", "groups": [["key", "public", "private"], ["fast", "speed", "slower"], ["tls", "exchange", "bulk", "data", "sign"]], "min_groups": 2}, "expected_route": "llm:"},
        {"id": "nf-code-1", "category": "coding", "prompt": "Write a concise Python function square_num(n) that returns n * n.", "expected": {"type": "rubric", "groups": [["def square_num"], ["return"]], "min_groups": 2}, "expected_route": "llm:"},

        # 9. Clarification & Live-data disclosure (2)
        {"id": "nf-clarify-1", "category": "clarification", "prompt": "Calculate the simple interest for my savings.", "expected": {"type": "clarification", "accept": ["principal", "interest rate", "provide"]}, "expected_route": "clarify"},
        {"id": "nf-live-1", "category": "unsupported_current", "prompt": "What is the current live gold price right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}, "expected_route": "unsupported-current"},
    ]
    assert len(cases) == 32
    return cases


def verify_zero_leakage(cases):
    known = set()
    for p in [
        ROOT / "datasets/intent/intent_dataset_v2.jsonl",
    ]:
        if p.exists():
            known |= {norm(json.loads(l)["text"]) for l in p.read_text().splitlines() if l.strip()}
    for p in [
        ROOT / "datasets/routing/routing_cases_v3.json",
        *list((ROOT / "datasets/evaluation").glob("*.json")),
    ]:
        if p.exists():
            d = json.loads(p.read_text())
            known |= {norm(c["prompt"]) for c in d.get("cases", []) if c.get("prompt")}
    for p in [
        ROOT / "backend/app/artifacts/experimental_colab/validated_prompt_examples.json",
        ROOT / "docs/results/api_performance_phase2/frozen_final_holdout_cases.json",
        ROOT / "docs/results/api_performance_phase2/frozen_independent_v2_cases.json",
        ROOT / "docs/results/final_benchmark/local_only/frozen_final_cases.json",
        ROOT / "docs/results/graph_calibration_v2/cases.json",
        ROOT / "docs/results/graph_calibration_v3/cases.json",
        ROOT / "docs/results/graph_calibration_v4/cases.json",
        ROOT / "docs/results/graph_calibration_v5/cases.json",
        ROOT / "docs/results/graph_calibration_v6/cases.json",
        ROOT / "docs/results/graph_calibration_v7/cases.json",
    ]:
        if p.exists():
            data = json.loads(p.read_text())
            known |= {norm(x.get("prompt") or x.get("question")) for x in data if x.get("prompt") or x.get("question")}
    overlap = [c["id"] for c in cases if norm(c["prompt"]) in known]
    assert not overlap, f"Prompt leakage detected: {overlap}"


async def unload_ollama():
    import httpx
    try:
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", timeout=10) as c:
            ps = await c.get("/api/ps")
            if ps.status_code == 200:
                for m in ps.json().get("models", []):
                    await c.post("/api/generate", json={"model": m["name"], "keep_alive": 0})
    except Exception:
        pass


async def run_arm(case, arm, provider_mode, budget, benchmarks_mod, doc_extract, Execution, Request, storage):
    docs, atts = [], []
    if "doc_txt" in case:
        name, txt = case["doc_txt"]
        docs = [storage.ingest(name, [(None, txt)])]
    if "doc_pdf" in case:
        name, raw = case["doc_pdf"]
        pages, meta, mime = doc_extract(name, raw)
        docs = [storage.ingest(name, pages, len(raw), raw, meta, mime)]
    if "csv" in case:
        name, raw_csv = case["csv"]
        aid = uuid.uuid4().hex
        with storage.db() as c:
            c.execute("INSERT INTO attachments(id,name,mime,payload,created,owner_id) VALUES(?,?,?,?,datetime('now'),?)", (aid, name, "text/csv", raw_csv.encode(), "__local__"))
        atts = [aid]

    req = Request(
        prompt=case["prompt"],
        routing_mode="production",
        baseline="fixed_light" if arm == "fixed" else False,
        document_ids=docs,
        attachment_ids=atts,
        mode="live",
        provider_mode=provider_mode,
        threshold=0.8,
        budget=budget,
    )
    e = Execution(req)
    await e.run()
    t = e.trace
    g = benchmarks_mod.grade(case, t)
    route_id = t["plans"][-1]["id"] if t.get("plans") else None
    initial_route_id = t["plans"][0]["id"] if t.get("plans") else None
    exp_route = case.get("expected_route", "")
    routing_correct = None
    if arm == "adaptive" and exp_route:
        check_id = initial_route_id if route_id == "verify-existing" else route_id
        routing_correct = check_id.startswith(exp_route) if (check_id and exp_route.endswith(":")) else (check_id == exp_route)
    err = t.get("error") or {}
    term = t.get("termination") or ""
    timeout = "timeout" in (err.get("category", "") + " " + term).lower() or "deadline" in term.lower()
    return {
        "case_id": case["id"],
        "category": case["category"],
        "arm": arm,
        "prompt": case["prompt"],
        "status": t["status"],
        "correct": bool(g["correct"]),
        "grading": g["method"],
        "routing_correct": routing_correct,
        "route": route_id,
        "duration_ms": t["duration_ms"],
        "timing": t.get("timing"),
        "tokens": t["tokens"],
        "model_calls": t["provider_attempts"],
        "tool_calls": t["tool_calls"],
        "escalations": t["escalations"],
        "cost": t["cost"],
        "models_used": t["models_used"],
        "verification": (t.get("verification") or {}).get("status"),
        "verified": bool((t.get("confidence") or {}).get("verified")),
        "local_execution": t["provider_attempts"] == 0,
        "failure_category": err.get("category"),
        "timeout": timeout,
        "answer": t["answer"],
        "termination": term,
    }


async def run_phase(suite, phase_name, provider_mode, warm, out_dir, seconds, benchmarks_mod, doc_extract, Execution, Request, Budget, storage, local_provider):
    from backend.app.execution import DET_CACHE_ENABLED, _DET_CACHE
    from backend.app.storage import RETRIEVE_CACHE_ENABLED, _RETRIEVE_CACHE

    _DET_CACHE.clear()
    _RETRIEVE_CACHE.clear()
    t_det = DET_CACHE_ENABLED.set(warm)
    t_ret = RETRIEVE_CACHE_ENABLED.set(warm)
    try:
        if not warm:
            await unload_ollama()
            await local_provider.refresh()
        else:
            await local_provider.refresh()
            await local_provider.preload_light()

        budget = Budget(model_calls=2, tool_calls=12, escalations=1, seconds=seconds, output_tokens=512, max_cost=0.0 if provider_mode == "LOCAL_ONLY" else 0.05)
        rows = []
        for i, case in enumerate(suite):
            order = ("adaptive", "fixed") if i % 2 == 0 else ("fixed", "adaptive")
            for arm in order:
                if not warm and arm == "adaptive":
                    # Preserve cold-start measurement fairness for LLM cases if needed
                    pass
                row = await run_arm(case, arm, provider_mode, budget, benchmarks_mod, doc_extract, Execution, Request, storage)
                rows.append(row)
                print(f"[{phase_name}] {case['id']:13} {arm:8} ok={str(row['correct']):5} {row['duration_ms']:7.1f}ms route={row['route']}", flush=True)
                if provider_mode == "HYBRID_FREE" and row["model_calls"] > 0:
                    await asyncio.sleep(1.5)
        comp = benchmarks_mod.compare(rows)
        (out_dir / f"{phase_name}_observations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out_dir / f"{phase_name}_report.json").write_text(json.dumps({"phase": phase_name, "provider_mode": provider_mode, "warm": warm, "comparison": comp}, indent=2))
        return comp
    finally:
        DET_CACHE_ENABLED.reset(t_det)
        RETRIEVE_CACHE_ENABLED.reset(t_ret)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="LOCAL_ONLY", choices=("LOCAL_ONLY", "HYBRID_FREE"))
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/final_benchmark_v2")
    p.add_argument("--confirm-free-accounts", action="store_true")
    p.add_argument("--seconds", type=float, default=20.0)
    args = p.parse_args()
    out_dir = args.output / args.provider_mode.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    from backend.app.configuration import load_environment
    load_environment()
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix=f"cognix-bench2-{args.provider_mode.lower()}-")
    os.environ["FREE_TIER_ONLY"] = "true"
    if args.confirm_free_accounts:
        for prov in ("GEMINI", "GROQ"):
            k = os.getenv(prov + "_API_KEY", "")
            if k:
                os.environ[prov + "_FREE_PLAN_CONFIRMED"] = "true"
                os.environ[prov + "_FREE_PLAN_FINGERPRINT"] = hashlib.sha256(k.encode()).hexdigest()[:12]

    from backend.app import benchmarks, cloud_providers, local_provider, providers, storage
    from backend.app.documents import extract as doc_extract
    from backend.app.execution import Execution
    from backend.app.schemas import Budget, Request

    storage.init()
    storage.RECORD_OBSERVATIONS.set(False)
    providers.PROVIDER_MODE.set(args.provider_mode)
    if args.provider_mode == "HYBRID_FREE":
        await cloud_providers.discover(force=True)
        await providers.discover_models(force=True)

    suite = build_fresh_suite()
    verify_zero_leakage(suite)
    (out_dir / "frozen_cases.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "doc_pdf"} for c in suite], indent=2))

    cold_comp = await run_phase(suite, "cold", args.provider_mode, False, out_dir, args.seconds, benchmarks, doc_extract, Execution, Request, Budget, storage, local_provider)
    warm_comp = await run_phase(suite, "warm", args.provider_mode, True, out_dir, args.seconds, benchmarks, doc_extract, Execution, Request, Budget, storage, local_provider)
    summary = {"provider_mode": args.provider_mode, "cases": len(suite), "zero_leakage_verified": True, "cold_start": cold_comp, "warm_start": warm_comp}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== FINAL SUMMARY ===", args.provider_mode)
    print(json.dumps({"cold_adaptive": cold_comp["adaptive"], "cold_fixed": cold_comp["fixed"], "warm_adaptive": warm_comp["adaptive"], "warm_fixed": warm_comp["fixed"]}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
