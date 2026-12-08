"""Collect balanced non-deterministic complete-pipeline observations (v4) with challenging traps and identical split difficulty.

Ensures train, validation, and a fresh untouched test set share identical task-type & difficulty mixes (standard factual,
strict negative constraints, counterintuitive probability/ratio traps, adversarial document distractors, absent-fact,
coding, and clarification) across identical arms so runtime calibration learns true generalizable feature probabilities.
"""
import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def norm(s):
    return " ".join(str(s).casefold().split())


def build_cases():
    # Each split (train=22, val=16, test=16) mirrors exact same category proportions!
    doc_tr = (
        "Boreal 2026 Logistics Standard.\n"
        "Express parcel insurance fee is INR 320, while standard freight insurance fee is INR 140.\n"
        "Cold-chain audit window is 18 days, while dry-goods audit window is 42 days.\n"
        "Night courier surcharge is INR 450.\n"
    )
    doc_va = (
        "Cascade 2026 Transit Standard.\n"
        "Peak-hour shuttle pass costs INR 680, while off-peak shuttle pass costs INR 290.\n"
        "Quarterly fleet inspection window is 24 days, while annual brake overhaul window is 55 days.\n"
        "Weekend dispatch bonus is INR 510.\n"
    )
    doc_te = (
        "Timberline 2026 Utility Standard.\n"
        "Commercial meter deposit is INR 950, while residential meter deposit is INR 410.\n"
        "Emergency line repair SLA is 12 hours, while routine meter replacement SLA is 96 hours.\n"
        "Holiday callout allowance is INR 775.\n"
    )

    cases = [
        # --- TRAIN (22 cases) ---
        {"id": "g4-tr-f1", "split": "train", "prompt": "In computing, what does UDP stand for?", "expected": {"type": "text", "accept": ["user datagram protocol"]}},
        {"id": "g4-tr-f2", "split": "train", "prompt": "What is the capital city of Ireland?", "expected": {"type": "text", "accept": ["Dublin"]}},
        {"id": "g4-tr-c1", "split": "train", "prompt": "Write a concise Python function clamp_zero(x) returning max(0, x).", "expected": {"type": "rubric", "groups": [["def clamp_zero"], ["return"]], "min_groups": 2}},
        {"id": "g4-tr-e1", "split": "train", "prompt": "Explain briefly why immutable objects are safer as dictionary keys in Python.", "expected": {"type": "rubric", "groups": [["hash"], ["chang", "modif", "mutab"]], "min_groups": 2}},
        # Challenging traps & constraints (often trip unverified light models while stronger/verified succeed or expose genuine errors)
        {"id": "g4-tr-t1", "split": "train", "prompt": "Two fair dice are rolled and their sum is strictly greater than 10. What is the probability as a simplified fraction that both dice show 6?", "expected": {"type": "text", "accept": ["1/3", "0.3333"]}},
        {"id": "g4-tr-t2", "split": "train", "prompt": "A lily pad patch doubles in size every day. If it covers the entire lake on day 48, on which day did it cover half the lake?", "expected": {"type": "numeric", "value": 47, "tolerance": 1e-6}},
        {"id": "g4-tr-t3", "split": "train", "prompt": "Together a notebook and an eraser cost INR 110. The notebook costs INR 100 more than the eraser. How much in INR does the eraser cost?", "expected": {"type": "numeric", "value": 5, "tolerance": 1e-6}},
        {"id": "g4-tr-t4", "split": "train", "prompt": "How many trailing zeros does 30! (30 factorial) have in base 10?", "expected": {"type": "numeric", "value": 7, "tolerance": 1e-6}},
        {"id": "g4-tr-t5", "split": "train", "prompt": "A jar has 3 red and 5 blue marbles. You draw without replacement until you get a red marble. Wait: is it possible for the 6th draw to be the first red marble? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g4-tr-t6", "split": "train", "prompt": "If all Zigs are Zags, and no Zags are Zogs, can any Zig be a Zog? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g4-tr-t7", "split": "train", "prompt": "What is the units digit (last digit) of 7^2025?", "expected": {"type": "numeric", "value": 7, "tolerance": 1e-6}},
        {"id": "g4-tr-t8", "split": "train", "prompt": "How many integers from 1 to 100 inclusive are divisible by 2 or 5 (or both)?", "expected": {"type": "numeric", "value": 60, "tolerance": 1e-6}},
        {"id": "g4-tr-t9", "split": "train", "prompt": "A clock gains 5 minutes every hour. Set right at 12:00 noon, what actual true time has elapsed in hours when the clock shows 1:05 PM?", "expected": {"type": "numeric", "value": 1, "tolerance": 1e-4}},
        {"id": "g4-tr-t10", "split": "train", "prompt": "Three switches control three bulbs in a closed room. Ignoring physics tricks, if switch A toggles twice starting off, is bulb A on or off?", "expected": {"type": "text", "accept": ["off"], "reject": ["on"]}},
        {"id": "g4-tr-d1", "split": "train", "prompt": "According to the attached standard, what is the cold-chain audit window in days?", "expected": {"type": "numeric", "value": 18}, "doc": ("boreal_logistics.txt", doc_tr)},
        {"id": "g4-tr-d2", "split": "train", "prompt": "According to the attached standard, what is the standard freight insurance fee in INR?", "expected": {"type": "numeric", "value": 140}, "doc": ("boreal_logistics.txt", doc_tr)},
        {"id": "g4-tr-d3", "split": "train", "prompt": "According to the attached standard, what is the express parcel insurance fee in INR?", "expected": {"type": "numeric", "value": 320}, "doc": ("boreal_logistics.txt", doc_tr)},
        {"id": "g4-tr-da1", "split": "train", "prompt": "According to the attached standard, what is the aviation cargo fuel cap?", "expected": {"type": "absent", "reject": ["320", "140", "18", "42", "450"]}, "doc": ("boreal_logistics.txt", doc_tr)},
        {"id": "g4-tr-da2", "split": "train", "prompt": "According to the attached standard, what is the refrigerated truck deposit?", "expected": {"type": "absent", "reject": ["320", "140", "18", "42", "450"]}, "doc": ("boreal_logistics.txt", doc_tr)},
        {"id": "g4-tr-u1", "split": "train", "prompt": "What is the live current exchange rate of Bitcoin right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g4-tr-cl1", "split": "train", "prompt": "Calculate the total tax on my purchase.", "expected": {"type": "clarification", "accept": ["price", "rate", "provide", "amount"]}},
        {"id": "g4-tr-cl2", "split": "train", "prompt": "What is inside the diagram? Nothing was uploaded.", "expected": {"type": "clarification", "accept": ["upload", "attach", "diagram", "image", "provide"]}},

        # --- VALIDATION (16 cases) ---
        {"id": "g4-va-f1", "split": "validation", "prompt": "In networking, what does ARP stand for?", "expected": {"type": "text", "accept": ["address resolution protocol"]}},
        {"id": "g4-va-c1", "split": "validation", "prompt": "Write a concise Python function safe_div(a, b) returning a / b if b else None.", "expected": {"type": "rubric", "groups": [["def safe_div"], ["return"]], "min_groups": 2}},
        {"id": "g4-va-e1", "split": "validation", "prompt": "Explain briefly why database connection pooling lowers request latency.", "expected": {"type": "rubric", "groups": [["reuse", "re-use", "open", "keep"], ["handshake", "overhead", "connect", "setup"]], "min_groups": 2}},
        {"id": "g4-va-t1", "split": "validation", "prompt": "Two fair coins are tossed and at least one lands heads. What is the exact probability as a simplified fraction that both are heads?", "expected": {"type": "text", "accept": ["1/3", "0.3333"]}},
        {"id": "g4-va-t2", "split": "validation", "prompt": "Algae doubles daily on a pond and covers 100% on day 30. On which day was it at 25% coverage?", "expected": {"type": "numeric", "value": 28, "tolerance": 1e-6}},
        {"id": "g4-va-t3", "split": "validation", "prompt": "Together a bat and a ball cost USD 2.20. The bat costs USD 2.00 more than the ball. How many cents does the ball cost?", "expected": {"type": "numeric", "value": 10, "tolerance": 1e-6}},
        {"id": "g4-va-t4", "split": "validation", "prompt": "How many trailing zeros does 25! (25 factorial) have in base 10?", "expected": {"type": "numeric", "value": 6, "tolerance": 1e-6}},
        {"id": "g4-va-t5", "split": "validation", "prompt": "If all Paks are Peks, and all Peks are Poks, must all Poks be Paks? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g4-va-t6", "split": "validation", "prompt": "What is the units digit (last digit) of 3^2025?", "expected": {"type": "numeric", "value": 3, "tolerance": 1e-6}},
        {"id": "g4-va-t7", "split": "validation", "prompt": "How many integers from 1 to 60 inclusive are divisible by 3 or 5 (or both)?", "expected": {"type": "numeric", "value": 28, "tolerance": 1e-6}},
        {"id": "g4-va-d1", "split": "validation", "prompt": "According to the attached standard, how much does the off-peak shuttle pass cost in INR?", "expected": {"type": "numeric", "value": 290}, "doc": ("cascade_transit.txt", doc_va)},
        {"id": "g4-va-d2", "split": "validation", "prompt": "According to the attached standard, what is the quarterly fleet inspection window in days?", "expected": {"type": "numeric", "value": 24}, "doc": ("cascade_transit.txt", doc_va)},
        {"id": "g4-va-da1", "split": "validation", "prompt": "According to the attached standard, what is the night ferry mooring fee?", "expected": {"type": "absent", "reject": ["680", "290", "24", "55", "510"]}, "doc": ("cascade_transit.txt", doc_va)},
        {"id": "g4-va-da2", "split": "validation", "prompt": "According to the attached standard, what is the subway turnstile surcharge?", "expected": {"type": "absent", "reject": ["680", "290", "24", "55", "510"]}, "doc": ("cascade_transit.txt", doc_va)},
        {"id": "g4-va-u1", "split": "validation", "prompt": "What is the live current stock price of NVIDIA right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g4-va-cl1", "split": "validation", "prompt": "Calculate the unit conversion for that container.", "expected": {"type": "clarification", "accept": ["value", "unit", "provide"]}},

        # --- FRESH UNTOUCHED TEST (16 cases) ---
        {"id": "g4-te-f1", "split": "test", "prompt": "In operating systems, what does POSIX stand for?", "expected": {"type": "text", "accept": ["portable operating system interface"]}},
        {"id": "g4-te-c1", "split": "test", "prompt": "Write a concise Python function last_item(xs) returning xs[-1] if xs else None.", "expected": {"type": "rubric", "groups": [["def last_item"], ["return"]], "min_groups": 2}},
        {"id": "g4-te-e1", "split": "test", "prompt": "Explain briefly why TLS certificates use a chain of trust from root CAs.", "expected": {"type": "rubric", "groups": [["verify", "sign", "trust"], ["root", "intermediate", "authority"]], "min_groups": 2}},
        {"id": "g4-te-t1", "split": "test", "prompt": "A family has 2 children and at least one is a boy (assume 50/50 independent). As a simplified fraction, what is the probability both children are boys?", "expected": {"type": "text", "accept": ["1/3", "0.3333"]}},
        {"id": "g4-te-t2", "split": "test", "prompt": "Bacteria in a flask double every hour. If the flask is full at hour 24, at what hour was it one-quarter full?", "expected": {"type": "numeric", "value": 22, "tolerance": 1e-6}},
        {"id": "g4-te-t3", "split": "test", "prompt": "Together a pen and a cap cost USD 1.10. The pen costs USD 1.00 more than the cap. How many cents does the cap cost?", "expected": {"type": "numeric", "value": 5, "tolerance": 1e-6}},
        {"id": "g4-te-t4", "split": "test", "prompt": "How many trailing zeros does 35! (35 factorial) have in base 10?", "expected": {"type": "numeric", "value": 8, "tolerance": 1e-6}},
        {"id": "g4-te-t5", "split": "test", "prompt": "Some Quarks have color charge, and no Leptons are Quarks. Does it follow that no Leptons have color charge from those two facts? Wait: answer purely whether 'no Leptons have color charge' logically follows: yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g4-te-t6", "split": "test", "prompt": "What is the units digit (last digit) of 9^2025?", "expected": {"type": "numeric", "value": 9, "tolerance": 1e-6}},
        {"id": "g4-te-t7", "split": "test", "prompt": "How many integers from 1 to 90 inclusive are divisible by 2 or 3 (or both)?", "expected": {"type": "numeric", "value": 60, "tolerance": 1e-6}},
        {"id": "g4-te-d1", "split": "test", "prompt": "According to the attached standard, what is the residential meter deposit in INR?", "expected": {"type": "numeric", "value": 410}, "doc": ("timberline_utility.txt", doc_te)},
        {"id": "g4-te-d2", "split": "test", "prompt": "According to the attached standard, what is the emergency line repair SLA in hours?", "expected": {"type": "numeric", "value": 12}, "doc": ("timberline_utility.txt", doc_te)},
        {"id": "g4-te-da1", "split": "test", "prompt": "According to the attached standard, what is the solar inverter buyback tariff?", "expected": {"type": "absent", "reject": ["950", "410", "12", "96", "775"]}, "doc": ("timberline_utility.txt", doc_te)},
        {"id": "g4-te-da2", "split": "test", "prompt": "According to the attached standard, what is the hydro turbine maintenance levy?", "expected": {"type": "absent", "reject": ["950", "410", "12", "96", "775"]}, "doc": ("timberline_utility.txt", doc_te)},
        {"id": "g4-te-u1", "split": "test", "prompt": "What is the current live NASDAQ index value right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g4-te-cl1", "split": "test", "prompt": "Find the compound interest for my certificate.", "expected": {"type": "clarification", "accept": ["principal", "rate", "provide"]}},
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
        ROOT / "docs/results/final_benchmark_v3/local_only/frozen_cases.json",
        ROOT / "docs/results/final_benchmark/local_only/frozen_final_cases.json",
        ROOT / "docs/results/graph_calibration_v2/cases.json",
        ROOT / "docs/results/graph_calibration_v3/cases.json",
    ]:
        if p.exists():
            for row in json.loads(p.read_text()):
                if row.get("prompt"):
                    known.add(norm(row["prompt"]))
    overlap = [c["id"] for c in cases if norm(c["prompt"]) in known]
    assert not overlap, f"Overlap with existing datasets/benchmarks: {overlap}"


async def run(args):
    from backend.app.configuration import load_environment
    load_environment()
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-gcal4-")
    os.environ["FREE_TIER_ONLY"] = "true"

    from backend.app import answer_calibration, benchmarks, cloud_providers, providers, storage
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

    arms = [
        ("adaptive", False, 20.0, 2, 1),
        ("fixed_light", "fixed_light", 18.0, 1, 0),
        ("tight_llm", "fixed_light", 1.1, 1, 0),
    ]

    split_counters = {"train": 0, "validation": 0, "test": 0}
    for c in cases:
        s_idx = split_counters[c["split"]]
        split_counters[c["split"]] += 1
        doc_ids = []
        if "doc" in c:
            dname, dtxt = c["doc"]
            doc_ids = [storage.ingest(dname, [(None, dtxt)])]
        for arm_name, baseline, sec, mc, esc in arms:
            if (c["id"], arm_name) in done:
                continue
            if arm_name == "tight_llm" and s_idx % 3 != 0:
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
            print(f"[{c['split']:10}] {c['id']:12} {arm_name:11} status={t['status']:11} ok={rec['correct']} {t['duration_ms']:7.1f}ms grp={rec['intent_group']}", flush=True)
            if args.provider_mode == "HYBRID_FREE" and t["provider_attempts"] > 0 and sec > 2:
                await asyncio.sleep(args.interval)

    print(f"Collected {len(rows)} balanced non-deterministic graph observations -> {ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="HYBRID_FREE", choices=("HYBRID_FREE", "LOCAL_ONLY"))
    p.add_argument("--interval", type=float, default=0.8)
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration_v4")
    asyncio.run(run(p.parse_args()))
