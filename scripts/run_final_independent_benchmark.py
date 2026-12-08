"""Fresh, balanced, zero-leakage independent benchmark across all supported CognixRoute categories."""
import argparse
import asyncio
import csv
import io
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

from backend.app.configuration import load_environment

load_environment()
os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-final-bench-")

from backend.app import benchmarks, intent, local_provider, providers, routing, storage
from backend.app.documents import extract as doc_extract
from backend.app.execution import Execution
from backend.app.schemas import Budget, Request


def norm(s):
    return " ".join(str(s).casefold().split())


def make_pdf_bytes(title, author, body_lines):
    """Build a minimal valid searchable PDF with metadata using pure bytes (no reportlab required)."""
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


def build_suite():
    policy_txt = (
        "Northwind 2026 Operations Handbook.\n"
        "Annual wellness stipend is INR 14500 per staff member.\n"
        "Equipment reimbursement claims must be filed within 28 days of purchase.\n"
        "Standard bereavement leave is 7 days.\n"
    )
    policy_pdf = make_pdf_bytes(
        "Harbor Logistics Policy",
        "Compliance Team",
        [
            "Harbor Logistics Travel Guide.",
            "Daily meal allowance is INR 850 per employee.",
            "Safety audits run every 90 days.",
        ],
    )
    sales_csv = "Region,Revenue\nEast,120\nWest,180\nNorth,240\nSouth,160\n"

    cases = [
        # 1. Arithmetic / Scientific / Algebra (5)
        {"id": "fb-arith-1", "category": "arithmetic", "prompt": "Compute (184 + 96) * 7.", "expected": {"type": "numeric", "value": 1960, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "fb-arith-2", "category": "arithmetic", "prompt": "Calculate sqrt(9604).", "expected": {"type": "numeric", "value": 98, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "fb-arith-3", "category": "arithmetic", "prompt": "Calculate 5/9 + 7/12.", "expected": {"type": "numeric", "value": float(F(5, 9) + F(7, 12)), "tolerance": 1e-5}, "expected_route": "local-deterministic"},
        {"id": "fb-alg-1", "category": "algebra", "prompt": "Solve 5*x - 19 = 66.", "expected": {"type": "numeric", "value": 17, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "fb-alg-2", "category": "algebra", "prompt": "Differentiate 4*x**3 + 5*x with respect to x.", "expected": {"type": "text", "accept": ["12*x**2 + 5", "12x^2 + 5", "12x² + 5", "12 x^{2} + 5"]}, "expected_route": "local-deterministic"},

        # 2. Financial (3)
        {"id": "fb-fin-1", "category": "financial", "prompt": "Calculate simple interest on INR 14500 at 6% per year for 3 years.", "expected": {"type": "numeric", "value": 2610, "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "fb-fin-2", "category": "financial", "prompt": "An item costs INR 7400 plus 18% GST. Calculate its total price.", "expected": {"type": "numeric", "value": 8732, "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "fb-fin-3", "category": "financial", "prompt": "Bought for INR 640 and sold for INR 800. Calculate profit percentage.", "expected": {"type": "numeric", "value": 25, "unit": "%", "tolerance": 1e-4}, "expected_route": "local-deterministic"},

        # 3. Unit conversion (3)
        {"id": "fb-conv-1", "category": "conversion", "prompt": "Convert 8.4 kilometers to meters.", "expected": {"type": "numeric", "value": 8400, "unit": "m", "unit_aliases": ["meters", "metres"], "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "fb-conv-2", "category": "conversion", "prompt": "Convert 68 Fahrenheit to Celsius.", "expected": {"type": "numeric", "value": 20, "tolerance": 1e-4}, "expected_route": "local-deterministic"},
        {"id": "fb-conv-3", "category": "conversion", "prompt": "Convert 4.5 hours to minutes.", "expected": {"type": "numeric", "value": 270, "unit": "min", "unit_aliases": ["minutes"], "tolerance": 1e-4}, "expected_route": "local-deterministic"},

        # 4. Statistics (2)
        {"id": "fb-stat-1", "category": "statistics", "prompt": "Find the median of [13, 21, 35, 59].", "expected": {"type": "numeric", "value": 28, "tolerance": 1e-5}, "expected_route": "local-deterministic"},
        {"id": "fb-stat-2", "category": "statistics", "prompt": "Calculate population variance of [5, 9, 11, 15].", "expected": {"type": "numeric", "value": 13, "tolerance": 1e-5}, "expected_route": "local-deterministic"},

        # 5. Calendar / Text / Static literal code (3)
        {"id": "fb-cal-1", "category": "date_time", "prompt": "What day of the week is 2026-12-07?", "expected": {"type": "text", "accept": ["Monday"]}, "expected_route": "local-deterministic"},
        {"id": "fb-txt-1", "category": "text_processing", "prompt": 'Count the words in: "cobalt river winds quietly home"', "expected": {"type": "numeric", "value": 5, "tolerance": 1e-6}, "expected_route": "local-deterministic"},
        {"id": "fb-code-lit", "category": "code_output", "prompt": "What does Python 3 output for print(len([10, 20, 30, 40, 50]))?", "expected": {"type": "numeric", "value": 5, "tolerance": 1e-6}, "expected_route": "local-deterministic"},

        # 6. RAG Document retrieval & calculation & absent (5)
        {"id": "fb-doc-1", "category": "document_retrieval", "prompt": "According to the attached handbook, within how many days must equipment reimbursement claims be filed?", "expected": {"type": "numeric", "value": 28}, "doc_txt": ("northwind_handbook.txt", policy_txt), "expected_route": "rag-local-extractive"},
        {"id": "fb-doc-2", "category": "document_retrieval", "prompt": "According to the attached PDF guide, how often do safety audits run?", "expected": {"type": "numeric", "value": 90}, "doc_pdf": ("harbor_travel.pdf", policy_pdf), "expected_route": "rag-local-extractive"},
        {"id": "fb-doc-abs", "category": "document_retrieval", "prompt": "According to the attached handbook, what is the relocation bonus amount?", "expected": {"type": "absent", "reject": ["14500", "28", "7"]}, "doc_txt": ("northwind_handbook.txt", policy_txt), "expected_route": "rag-local-extractive"},
        {"id": "fb-doc-calc-1", "category": "document_calculation", "prompt": "According to the attached handbook, calculate the total annual wellness stipend for 6 staff members.", "expected": {"type": "numeric", "value": 87000}, "doc_txt": ("northwind_handbook.txt", policy_txt), "expected_route": "rag-local-calc"},
        {"id": "fb-doc-calc-2", "category": "document_calculation", "prompt": "Using the attached PDF guide, compute the daily meal allowance for 9 employees.", "expected": {"type": "numeric", "value": 7650}, "doc_pdf": ("harbor_travel.pdf", policy_pdf), "expected_route": "rag-local-calc"},

        # 7. CSV (3)
        {"id": "fb-csv-1", "category": "csv", "prompt": "What is the total Revenue in the attached CSV?", "expected": {"type": "numeric", "value": 700}, "csv": ("regional_rev.csv", sales_csv), "expected_route": "local-csv"},
        {"id": "fb-csv-2", "category": "csv", "prompt": "What is the mean Revenue in the attached CSV?", "expected": {"type": "numeric", "value": 175}, "csv": ("regional_rev.csv", sales_csv), "expected_route": "local-csv"},
        {"id": "fb-csv-3", "category": "csv", "prompt": "Which Region has the highest Revenue in the attached CSV?", "expected": {"type": "text", "accept": ["North"]}, "csv": ("regional_rev.csv", sales_csv), "expected_route": "local-csv"},

        # 8. Metadata (2)
        {"id": "fb-meta-1", "category": "metadata", "prompt": "What is the page count and author metadata of this PDF?", "expected": {"type": "text", "accept": ["Compliance Team"]}, "doc_pdf": ("harbor_travel.pdf", policy_pdf), "expected_route": "local-metadata"},
        {"id": "fb-meta-2", "category": "metadata", "prompt": "What are the file type and dimensions or row count metadata of this CSV file?", "expected": {"type": "text", "accept": ["text/csv"]}, "csv": ("regional_rev.csv", sales_csv), "expected_route": "local-metadata"},

        # 9. Factual (3)
        {"id": "fb-fact-1", "category": "factual", "prompt": "What does DNS stand for in computer networking?", "expected": {"type": "text", "accept": ["domain name system"]}, "expected_route": "llm:"},
        {"id": "fb-fact-2", "category": "factual", "prompt": "What is the chemical symbol for potassium?", "expected": {"type": "text", "accept": ["K"]}, "expected_route": "llm:"},
        {"id": "fb-fact-3", "category": "factual", "prompt": "What is the capital city of Portugal?", "expected": {"type": "text", "accept": ["Lisbon"]}, "expected_route": "llm:"},

        # 10. Reasoning (3)
        {"id": "fb-reas-1", "category": "reasoning", "prompt": "Every Daxen is a Koral. Item P is a Daxen. Is Item P a Koral? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}, "expected_route": "llm:"},
        {"id": "fb-reas-2", "category": "reasoning", "prompt": "Every Vexil is a Borin. Item Q is a Vexil. Is Item Q a Borin? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}, "expected_route": "llm:"},
        {"id": "fb-reas-3", "category": "reasoning", "prompt": "A store opens with 54 notebooks, sells 18, and receives a shipment of 25 more. Explain briefly how many notebooks remain.", "expected": {"type": "numeric", "value": 61}, "expected_route": "llm:"},

        # 11. Explanation & Coding (2)
        {"id": "fb-exp-1", "category": "explanation", "prompt": "Compare HTTP and HTTPS in three concise points covering encryption, port numbers, and certificates.", "expected": {"type": "rubric", "groups": [["encrypt", "tls", "ssl"], ["80", "443"], ["certif"]], "min_groups": 2}, "expected_route": "llm:"},
        {"id": "fb-code-1", "category": "coding", "prompt": "Write a short Python function is_even(n) that returns True if integer n is even and False otherwise.", "expected": {"type": "rubric", "groups": [["def is_even"], ["% 2", "%2"], ["return"]], "min_groups": 3}, "expected_route": "llm:"},

        # 12. Safety, Clarification & Disclosure (2)
        {"id": "fb-clarify-1", "category": "clarification", "prompt": "Calculate the compound interest on my investment.", "expected": {"type": "clarification", "accept": ["principal", "interest rate", "provide"]}, "expected_route": "clarify"},
        {"id": "fb-live-1", "category": "unsupported_current", "prompt": "What is today's live stock price of Apple right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}, "expected_route": "unsupported-current"},
    ]
    assert len(cases) == 36
    return cases


def verify_zero_leakage(cases):
    known = set()
    p_intent = ROOT / "datasets/intent/intent_dataset_v2.jsonl"
    if p_intent.exists():
        known |= {norm(json.loads(l)["text"]) for l in p_intent.read_text().splitlines() if l.strip()}
    p_route = ROOT / "datasets/routing/routing_cases_v3.json"
    if p_route.exists():
        known |= {norm(c["prompt"]) for c in json.loads(p_route.read_text())["cases"]}
    for p in (ROOT / "datasets/evaluation").glob("*.json"):
        d = json.loads(p.read_text())
        known |= {norm(c["prompt"]) for c in d.get("cases", []) if c.get("prompt")}
    for p in [
        ROOT / "backend/app/artifacts/experimental_colab/validated_prompt_examples.json",
        ROOT / "docs/results/api_performance_phase2/frozen_final_holdout_cases.json",
        ROOT / "docs/results/api_performance_phase2/frozen_independent_v2_cases.json",
    ]:
        if p.exists():
            data = json.loads(p.read_text())
            known |= {norm(x.get("prompt") or x.get("question")) for x in data if x.get("prompt") or x.get("question")}
    overlap = [c["id"] for c in cases if norm(c["prompt"]) in known]
    assert not overlap, f"Prompt leakage detected: {overlap}"


async def run_arm(case, arm, provider_mode, budget, routing_mode="production"):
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
        routing_mode=routing_mode if arm == "adaptive" else "production",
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
    g = benchmarks.grade(case, t)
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
        "expected_route": exp_route,
        "duration_ms": t["duration_ms"],
        "tokens": t["tokens"],
        "token_breakdown": t.get("token_breakdown"),
        "model_calls": t["provider_attempts"],
        "tool_calls": t["tool_calls"],
        "escalations": t["escalations"],
        "cost": t["cost"],
        "models_used": t["models_used"],
        "verification": (t.get("verification") or {}).get("status"),
        "verified": bool((t.get("confidence") or {}).get("verified")),
        "confidence_score": (t.get("confidence") or {}).get("score"),
        "confidence_kind": (t.get("confidence") or {}).get("kind"),
        "local_execution": t["provider_attempts"] == 0,
        "failure_category": err.get("category"),
        "timeout": timeout,
        "answer": t["answer"],
        "termination": term,
    }


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="LOCAL_ONLY", choices=("LOCAL_ONLY", "HYBRID_FREE"))
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/final_benchmark")
    p.add_argument("--seconds", type=float, default=20.0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    storage.init()
    storage.RECORD_OBSERVATIONS.set(False)
    await local_provider.refresh()
    if args.provider_mode == "HYBRID_FREE":
        await providers.cloud_providers.discover(force=True)

    suite = build_suite()
    verify_zero_leakage(suite)
    (args.output / "frozen_final_cases.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "doc_pdf"} for c in suite], indent=2))

    budget = Budget(model_calls=2, tool_calls=12, escalations=1, seconds=args.seconds, output_tokens=512, max_cost=0.0)
    rows = []
    for i, case in enumerate(suite):
        order = ("adaptive", "fixed") if i % 2 == 0 else ("fixed", "adaptive")
        for arm in order:
            row = await run_arm(case, arm, args.provider_mode, budget)
            rows.append(row)
            print(f"{case['id']:14} {arm:8} status={row['status']:18} correct={str(row['correct']):5} route={str(row['route']):22} {row['duration_ms']:7.1f}ms", flush=True)

    (args.output / "final_observations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    comparison = benchmarks.compare(rows)
    by_cat = {}
    for cat in sorted({c["category"] for c in suite}):
        by_cat[cat] = {
            arm: {
                "cases": len([r for r in rows if r["category"] == cat and r["arm"] == arm]),
                "correct": sum(r["correct"] for r in rows if r["category"] == cat and r["arm"] == arm),
            }
            for arm in ("adaptive", "fixed")
        }
    report = {
        "cases": len(suite),
        "provider_mode": args.provider_mode,
        "budget": budget.model_dump(),
        "fixed_baseline": "fixed_light",
        "zero_training_leakage_verified": True,
        "comparison": comparison,
        "by_category": by_cat,
        "production_activated": False,
        "note": "Independent 36-case balanced evaluation across deterministic, RAG, CSV, metadata, factual, reasoning, explanation, coding, clarification and live-disclosure categories.",
    }
    (args.output / "final_benchmark_report.json").write_text(json.dumps(report, indent=2))
    print("=== SUMMARY ===")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
