"""Collect independently validated complete-pipeline graph observations with the exact 9 answer_calibration.py features.

Respects free-tier limits, keeps zero overlap with final benchmark test suites, preserves all incorrect/uncertain/failed
outcomes cleanly, and checkpoints incrementally.
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def norm(s):
    return " ".join(str(s).casefold().split())


def build_cases():
    doc_a = (
        "Meridian 2026 Employee Policy.\n"
        "Annual wellness benefit is INR 14000 per staff member.\n"
        "Expense reports must be approved within 19 business days.\n"
        "Remote internet stipend is INR 1800 per month.\n"
    )
    doc_b = (
        "Harborworks Safety & Leave Standard.\n"
        "Protective gear replacement occurs every 60 days.\n"
        "Night shift differential allowance is INR 950 per shift.\n"
        "Parental leave duration is 18 weeks.\n"
    )
    cases = [
        # --- TRAIN (18 cases) ---
        {"id": "gc-tr-arith-1", "split": "train", "prompt": "Compute (184 + 96) * 5.", "expected": {"type": "numeric", "value": 1400, "tolerance": 1e-6}},
        {"id": "gc-tr-perc-1", "split": "train", "prompt": "What is 15% of 2400?", "expected": {"type": "numeric", "value": 360, "tolerance": 1e-6}},
        {"id": "gc-tr-conv-1", "split": "train", "prompt": "Convert 7.5 kilograms to grams.", "expected": {"type": "numeric", "value": 7500, "tolerance": 1e-4}},
        {"id": "gc-tr-fin-1", "split": "train", "prompt": "An item costs INR 4500 plus 12% GST. Calculate its total price.", "expected": {"type": "numeric", "value": 5040, "tolerance": 1e-4}},
        {"id": "gc-tr-modpow-1", "split": "train", "prompt": "Compute the exact remainder when 19**17 is divided by 97.", "expected": {"type": "numeric", "value": pow(19, 17, 97), "tolerance": 1e-6}},
        {"id": "gc-tr-modpow-2", "split": "train", "prompt": "What is 23**13 modulo 101?", "expected": {"type": "numeric", "value": pow(23, 13, 101), "tolerance": 1e-6}},
        {"id": "gc-tr-comb-1", "split": "train", "prompt": "How many 4-letter strings without repeating letters can be formed from the set {A,B,C,D,E,F,G}?", "expected": {"type": "numeric", "value": 840, "tolerance": 1e-6}},
        {"id": "gc-tr-prime-1", "split": "train", "prompt": "Find the sum of all prime numbers strictly between 30 and 50.", "expected": {"type": "numeric", "value": 31 + 37 + 41 + 43 + 47, "tolerance": 1e-6}},
        {"id": "gc-tr-series-1", "split": "train", "prompt": "Compute the sum of squares 1^2 + 2^2 + ... + 14^2.", "expected": {"type": "numeric", "value": sum(i * i for i in range(1, 15)), "tolerance": 1e-6}},
        {"id": "gc-tr-trap-1", "split": "train", "prompt": "A train travels 120 km at 40 km/h and returns the same 120 km at 60 km/h. What is its average speed in km/h for the round trip?", "expected": {"type": "numeric", "value": 48, "tolerance": 1e-4}},
        {"id": "gc-tr-trap-2", "split": "train", "prompt": "Three workers build 3 widgets in 3 hours. Working at the same constant rate, how many hours do 12 workers take to build 12 widgets?", "expected": {"type": "numeric", "value": 3, "tolerance": 1e-4}},
        {"id": "gc-tr-doc-1", "split": "train", "prompt": "According to the attached policy, within how many business days must expense reports be approved?", "expected": {"type": "numeric", "value": 19}, "doc": ("meridian_policy.txt", doc_a)},
        {"id": "gc-tr-doc-abs", "split": "train", "prompt": "According to the attached policy, what is the relocation loan ceiling?", "expected": {"type": "absent", "reject": ["14000", "19", "1800"]}, "doc": ("meridian_policy.txt", doc_a)},
        {"id": "gc-tr-doc-calc", "split": "train", "prompt": "According to the attached policy, calculate the total remote internet stipend for 6 months.", "expected": {"type": "numeric", "value": 10800}, "doc": ("meridian_policy.txt", doc_a)},
        {"id": "gc-tr-fact-1", "split": "train", "prompt": "What chemical element has atomic number 79?", "expected": {"type": "text", "accept": ["gold", "Au"]}},
        {"id": "gc-tr-fact-2", "split": "train", "prompt": "In computing, what does HTTP stand for?", "expected": {"type": "text", "accept": ["hypertext transfer protocol"]}},
        {"id": "gc-tr-fact-3", "split": "train", "prompt": "What is the capital city of Switzerland?", "expected": {"type": "text", "accept": ["Bern"]}},
        {"id": "gc-tr-fact-4", "split": "train", "prompt": "In physics, what is the SI unit of electrical resistance?", "expected": {"type": "text", "accept": ["ohm"]}},
        {"id": "gc-tr-reas-1", "split": "train", "prompt": "All Oaks are Trees. Every Acorn comes from an Oak. If specimen Q is an Oak, is Q a Tree? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "gc-tr-reas-2", "split": "train", "prompt": "If 9 workers finish a wall in 4 days, how many days do 6 workers take at the same total work rate?", "expected": {"type": "numeric", "value": 6, "tolerance": 1e-4}},
        {"id": "gc-tr-reas-3", "split": "train", "prompt": "Find the sum of integers from 11 to 30 inclusive.", "expected": {"type": "numeric", "value": 410, "tolerance": 1e-6}},
        {"id": "gc-tr-doc-2", "split": "train", "prompt": "According to the attached standard, how many weeks is parental leave duration?", "expected": {"type": "numeric", "value": 18}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-tr-doc-abs2", "split": "train", "prompt": "According to the attached standard, what is the helicopter transport stipend?", "expected": {"type": "absent", "reject": ["60", "950", "18"]}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-tr-fact-5", "split": "train", "prompt": "What gas makes up roughly 78% of Earth's atmosphere?", "expected": {"type": "text", "accept": ["nitrogen"]}},
        {"id": "gc-tr-fact-6", "split": "train", "prompt": "In music notation, how many semitones are in one perfect octave?", "expected": {"type": "numeric", "value": 12}},
        {"id": "gc-tr-exp-1", "split": "train", "prompt": "Explain briefly why TCP uses a three-way handshake before sending data.", "expected": {"type": "rubric", "groups": [["syn"], ["ack"], ["sync", "establish", "connect"]], "min_groups": 2}},
        {"id": "gc-tr-clar-2", "split": "train", "prompt": "Convert this amount for my invoice.", "expected": {"type": "clarification", "accept": ["amount", "unit", "currency", "provide"]}},
        {"id": "gc-tr-code-1", "split": "train", "prompt": "Write a concise Python function cube_val(x) returning x ** 3.", "expected": {"type": "rubric", "groups": [["def cube_val"], ["return"]], "min_groups": 2}},
        {"id": "gc-tr-clar-1", "split": "train", "prompt": "Calculate the compound interest for my deposit.", "expected": {"type": "clarification", "accept": ["principal", "interest rate", "provide"]}},

        # --- VALIDATION (16 cases) ---
        {"id": "gc-va-arith-1", "split": "validation", "prompt": "Compute (312 - 72) / 12.", "expected": {"type": "numeric", "value": 20, "tolerance": 1e-6}},
        {"id": "gc-va-stat-1", "split": "validation", "prompt": "Find the median of [11, 19, 27, 43].", "expected": {"type": "numeric", "value": 23, "tolerance": 1e-5}},
        {"id": "gc-va-modpow-1", "split": "validation", "prompt": "Compute the exact remainder when 17**19 is divided by 89.", "expected": {"type": "numeric", "value": pow(17, 19, 89), "tolerance": 1e-6}},
        {"id": "gc-va-modpow-2", "split": "validation", "prompt": "Find the exact remainder of 29**11 modulo 103.", "expected": {"type": "numeric", "value": pow(29, 11, 103), "tolerance": 1e-6}},
        {"id": "gc-va-trap-1", "split": "validation", "prompt": "If 5 machines take 5 minutes to inspect 5 parts, how many minutes do 50 machines take to inspect 50 parts?", "expected": {"type": "numeric", "value": 5, "tolerance": 1e-4}},
        {"id": "gc-va-comb-1", "split": "validation", "prompt": "How many distinct subsets of size 3 can be chosen from a set of 10 distinct items?", "expected": {"type": "numeric", "value": 120, "tolerance": 1e-6}},
        {"id": "gc-va-series-1", "split": "validation", "prompt": "Calculate the sum of odd positive integers strictly less than 30.", "expected": {"type": "numeric", "value": sum(range(1, 30, 2)), "tolerance": 1e-6}},
        {"id": "gc-va-reas-1", "split": "validation", "prompt": "All Pines are Evergreens. No Deciduous trees are Evergreens. Is any Pine a Deciduous tree? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "gc-va-doc-1", "split": "validation", "prompt": "According to the attached standard, how often does protective gear replacement occur in days?", "expected": {"type": "numeric", "value": 60}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-va-doc-abs", "split": "validation", "prompt": "According to the attached standard, what is the hazard crane bonus?", "expected": {"type": "absent", "reject": ["60", "950", "18"]}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-va-doc-calc", "split": "validation", "prompt": "According to the attached standard, compute the night shift differential allowance for 8 shifts.", "expected": {"type": "numeric", "value": 7600}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-va-fact-1", "split": "validation", "prompt": "Which planet in our solar system has the largest diameter?", "expected": {"type": "text", "accept": ["Jupiter"]}},
        {"id": "gc-va-fact-2", "split": "validation", "prompt": "What is the chemical symbol for Tungsten?", "expected": {"type": "text", "accept": ["W"]}},
        {"id": "gc-va-exp-1", "split": "validation", "prompt": "Explain briefly in two bullets why indexing speeds up SQL database queries and one write-side cost.", "expected": {"type": "rubric", "groups": [["lookup", "scan", "search", "fast"], ["write", "insert", "update", "space", "storage"]], "min_groups": 2}},
        {"id": "gc-va-clar-1", "split": "validation", "prompt": "Compute the percentage discount for that item.", "expected": {"type": "clarification", "accept": ["price", "original", "discount", "provide"]}},
        {"id": "gc-va-code-1", "split": "validation", "prompt": "Write a concise Python function double_sum(a, b) returning 2 * (a + b).", "expected": {"type": "rubric", "groups": [["def double_sum"], ["return"]], "min_groups": 2}},

        # --- TEST (16 cases) ---
        {"id": "gc-te-fin-1", "split": "test", "prompt": "Calculate simple interest on INR 14000 at 6% per year for 3 years.", "expected": {"type": "numeric", "value": 2520, "tolerance": 1e-4}},
        {"id": "gc-te-conv-1", "split": "test", "prompt": "Convert 6.25 kilometers to meters.", "expected": {"type": "numeric", "value": 6250, "tolerance": 1e-4}},
        {"id": "gc-te-modpow-1", "split": "test", "prompt": "Compute the exact remainder when 13**21 is divided by 83.", "expected": {"type": "numeric", "value": pow(13, 21, 83), "tolerance": 1e-6}},
        {"id": "gc-te-modpow-2", "split": "test", "prompt": "Calculate 31**15 modulo 107.", "expected": {"type": "numeric", "value": pow(31, 15, 107), "tolerance": 1e-6}},
        {"id": "gc-te-trap-1", "split": "test", "prompt": "A boat goes 60 km downstream at 30 km/h and returns the same 60 km upstream at 15 km/h. What is its average speed in km/h?", "expected": {"type": "numeric", "value": 20, "tolerance": 1e-4}},
        {"id": "gc-te-prime-1", "split": "test", "prompt": "Find the sum of all prime numbers strictly between 20 and 40.", "expected": {"type": "numeric", "value": 23 + 29 + 31 + 37, "tolerance": 1e-6}},
        {"id": "gc-te-comb-1", "split": "test", "prompt": "How many distinct ways can 5 runners finish in 1st, 2nd, and 3rd place without ties?", "expected": {"type": "numeric", "value": 60, "tolerance": 1e-6}},
        {"id": "gc-te-reas-1", "split": "test", "prompt": "All Copper wires conduct electricity. Strand Z is made of Copper. Does Strand Z conduct electricity? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "gc-te-doc-1", "split": "test", "prompt": "According to the attached standard, how many weeks is parental leave duration?", "expected": {"type": "numeric", "value": 18}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-te-doc-abs", "split": "test", "prompt": "According to the attached standard, what is the underwater welding stipend?", "expected": {"type": "absent", "reject": ["60", "950", "18"]}, "doc": ("harbor_safety.txt", doc_b)},
        {"id": "gc-te-doc-calc", "split": "test", "prompt": "According to the attached policy, calculate the annual wellness benefit for 4 staff members.", "expected": {"type": "numeric", "value": 56000}, "doc": ("meridian_policy.txt", doc_a)},
        {"id": "gc-te-fact-1", "split": "test", "prompt": "What is the SI unit of electrical capacitance?", "expected": {"type": "text", "accept": ["farad"]}},
        {"id": "gc-te-fact-2", "split": "test", "prompt": "In computing, which HTTP status code indicates Not Found?", "expected": {"type": "text", "accept": ["404"]}},
        {"id": "gc-te-exp-1", "split": "test", "prompt": "Briefly contrast UDP and TCP in terms of connection state and delivery guarantee.", "expected": {"type": "rubric", "groups": [["connectionless", "handshake", "state"], ["reliab", "order", "guarantee", "ack"]], "min_groups": 2}},
        {"id": "gc-te-clar-1", "split": "test", "prompt": "Calculate the monthly EMI for that loan.", "expected": {"type": "clarification", "accept": ["principal", "rate", "tenure", "provide"]}},
        {"id": "gc-te-code-1", "split": "test", "prompt": "Write a concise Python function is_even(n) returning n % 2 == 0.", "expected": {"type": "rubric", "groups": [["def is_even"], ["return"]], "min_groups": 2}},
    ]
    return cases


def verify_zero_leakage(cases):
    known = set()
    for p in list((ROOT / "datasets/evaluation").glob("*.json")) + [ROOT / "datasets/routing/routing_cases_v3.json"]:
        if p.exists():
            d = json.loads(p.read_text())
            known |= {norm(c["prompt"]) for c in d.get("cases", []) if c.get("prompt")}
    for p in [
        ROOT / "docs/results/final_benchmark_v2/local_only/frozen_cases.json",
        ROOT / "docs/results/final_benchmark_v2/hybrid_free/frozen_cases.json",
        ROOT / "docs/results/final_benchmark/local_only/frozen_final_cases.json",
    ]:
        if p.exists():
            for row in json.loads(p.read_text()):
                if row.get("prompt"):
                    known.add(norm(row["prompt"]))
    overlap = [c["id"] for c in cases if norm(c["prompt"]) in known]
    assert not overlap, f"Overlap with held-out benchmark suites: {overlap}"


async def run(args):
    from backend.app.configuration import load_environment
    load_environment()
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-gcal-")
    os.environ["FREE_TIER_ONLY"] = "true"
    if args.confirm_free_accounts:
        for prov in ("GEMINI", "GROQ"):
            k = os.getenv(prov + "_API_KEY", "")
            if k:
                os.environ[prov + "_FREE_PLAN_CONFIRMED"] = "true"
                os.environ[prov + "_FREE_PLAN_FINGERPRINT"] = hashlib.sha256(k.encode()).hexdigest()[:12]

    from backend.app import answer_calibration, benchmarks, cloud_providers, local_provider, providers, storage
    from backend.app.execution import Execution
    from backend.app.schemas import Budget, Request

    storage.init()
    providers.PROVIDER_MODE.set(args.provider_mode)
    if args.provider_mode == "HYBRID_FREE":
        await cloud_providers.discover(force=True)
    await providers.discover_models(force=True)

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt = args.output / f"graph_observations_{args.provider_mode.lower()}.jsonl"
    existing = [json.loads(l) for l in ckpt.read_text().splitlines() if l.strip()] if ckpt.exists() else []
    done = {(r["case_id"], r["arm"]) for r in existing}
    rows = list(existing)

    cases = build_cases()
    verify_zero_leakage(cases)
    (args.output / "cases.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "doc"} for c in cases], indent=2))

    # Three distinct genuine arms produce natural runtime feature diversity:
    # 1) adaptive (tools/RAG/verify), 2) fixed_light (lightweight unverified baseline),
    # 3) tight_light (fixed_light with strict 1.2s deadline -> genuine timeout/unverified/failure diversity on hard prompts)
    arms = [
        ("adaptive", False, 20.0, 2, 1),
        ("fixed_light", "fixed_light", 18.0, 1, 0),
        ("tight_llm", "fixed_light", 1.2, 1, 0),
    ]

    for idx, c in enumerate(cases):
        doc_ids = []
        if "doc" in c:
            dname, dtxt = c["doc"]
            doc_ids = [storage.ingest(dname, [(None, dtxt)])]
        for arm_name, baseline, sec, mc, esc in arms:
            if (c["id"], arm_name) in done:
                continue
            # Deterministic subset for tight_llm so we capture genuine failure/timeout class without wasting quota
            if arm_name == "tight_llm" and idx % 2 != 0:
                continue
            req = Request(
                prompt=c["prompt"],
                mode="live",
                provider_mode=args.provider_mode,
                routing_mode="production",
                baseline=baseline,
                document_ids=doc_ids,
                threshold=0.8,
                budget=Budget(model_calls=mc, tool_calls=12, escalations=esc, seconds=sec, output_tokens=384, max_cost=0.05 if args.provider_mode == "HYBRID_FREE" else 0.0),
            )
            e = Execution(req)
            await e.run()
            t = e.trace
            g = benchmarks.grade(c, t)
            conf = t.get("confidence") or {}
            a = t.get("analysis") or {}
            plan = (t.get("plans") or [{}])[-1]
            feats = conf.get("features") or answer_calibration.features(a, conf.get("status") or "unverified", False, bool(t.get("error")), plan.get("expected_quality", 0.0))
            assert len(feats) == len(answer_calibration.NAMES)
            rec = {
                "case_id": c["id"],
                "split": c["split"],
                "arm": arm_name,
                "prompt": c["prompt"],
                "intent_group": a.get("group"),
                "intent": a.get("intent"),
                "status": t["status"],
                "verification_status": conf.get("status"),
                "correct": int(bool(g["correct"])),
                "grading_method": g["method"],
                "confidence_features": [float(v) for v in feats],
                "feature_names": list(answer_calibration.NAMES),
                "route": plan.get("id"),
                "models_used": t.get("models_used", []),
                "duration_ms": t["duration_ms"],
                "tokens": t.get("tokens"),
                "model_calls": t["provider_attempts"],
                "provider_mode": args.provider_mode,
            }
            rows.append(rec)
            done.add((c["id"], arm_name))
            with ckpt.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[{c['split']:10}] {c['id']:14} {arm_name:11} status={t['status']:11} ok={rec['correct']} {t['duration_ms']:7.1f}ms grp={rec['intent_group']}", flush=True)
            if args.provider_mode == "HYBRID_FREE" and t["provider_attempts"] > 0 and sec > 2:
                await asyncio.sleep(args.interval)

    print(f"Collected {len(rows)} graph observations -> {ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="HYBRID_FREE", choices=("HYBRID_FREE", "LOCAL_ONLY"))
    p.add_argument("--confirm-free-accounts", action="store_true")
    p.add_argument("--interval", type=float, default=1.4)
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration")
    asyncio.run(run(p.parse_args()))
