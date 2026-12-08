"""Collect diverse non-deterministic complete-pipeline graph observations (v3) with the 9 answer_calibration.py features.

Focuses strictly on non-proof runtime pathways (factual, translation, explanation, coding, reasoning, document QA,
absent-fact, clarification, and live-data disclosure) across identical balanced arm proportions in train, validation,
and a fresh untouched test set. Preserves zero prompt leakage against all benchmarks, datasets, and prior v2 collections.
"""
import argparse
import asyncio
import hashlib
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
    doc_tr = (
        "Northridge 2026 Lab Handbook.\n"
        "Biosafety cabinet recertification interval is 12 months.\n"
        "Guest visitor badges expire after 14 days.\n"
        "Cryo storage alarm threshold is -150 Celsius.\n"
    )
    doc_va = (
        "Oakwood 2026 Transit Manual.\n"
        "Electric shuttle charging cutoff is 85 percent.\n"
        "Monthly commuter pass renewal window is 10 days.\n"
        "Maintenance log retention is 36 months.\n"
    )
    doc_te = (
        "Pinecrest 2026 Civic Charter.\n"
        "Public archive scanning turnaround is 15 days.\n"
        "Temporary vendor permit fee is INR 2400.\n"
        "Council hearing quorum requires 7 members.\n"
    )

    cases = [
        # --- TRAIN (24 non-deterministic cases across 6 categories) ---
        {"id": "g3-tr-f1", "split": "train", "prompt": "What does HTTPS stand for on the web?", "expected": {"type": "text", "accept": ["hypertext transfer protocol secure"]}},
        {"id": "g3-tr-f2", "split": "train", "prompt": "Which noble gas has atomic number 10?", "expected": {"type": "text", "accept": ["neon"]}},
        {"id": "g3-tr-f3", "split": "train", "prompt": "What is the capital city of Norway?", "expected": {"type": "text", "accept": ["Oslo"]}},
        {"id": "g3-tr-f4", "split": "train", "prompt": "Which organ produces insulin in the human body?", "expected": {"type": "text", "accept": ["pancreas"]}},
        {"id": "g3-tr-t1", "split": "train", "prompt": "Translate 'Good morning' into French.", "expected": {"type": "text", "accept": ["bonjour"]}},
        {"id": "g3-tr-e1", "split": "train", "prompt": "Explain briefly in two bullets why B-trees work well for disk-backed database indexes.", "expected": {"type": "rubric", "groups": [["fanout", "branch", "block", "page"], ["seek", "disk", "height", "depth", "i/o"]], "min_groups": 2}},
        {"id": "g3-tr-e2", "split": "train", "prompt": "Compare stack and queue data structures in terms of insertion and removal order.", "expected": {"type": "rubric", "groups": [["lifo", "last-in", "last in"], ["fifo", "first-in", "first in"]], "min_groups": 2}},
        {"id": "g3-tr-c1", "split": "train", "prompt": "Write a concise Python function clamp_val(x, lo, hi) returning max(lo, min(hi, x)).", "expected": {"type": "rubric", "groups": [["def clamp_val"], ["return"]], "min_groups": 2}},
        {"id": "g3-tr-c2", "split": "train", "prompt": "Write a concise Python function reverse_str(s) returning s[::-1].", "expected": {"type": "rubric", "groups": [["def reverse_str"], ["return"]], "min_groups": 2}},
        {"id": "g3-tr-r1", "split": "train", "prompt": "Every Cedar is a Conifer. Sapling K is a Cedar. Is Sapling K a Conifer? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g3-tr-r2", "split": "train", "prompt": "No Ferns produce seeds. Specimen R produces seeds. Is Specimen R a Fern? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g3-tr-r3", "split": "train", "prompt": "A cyclist rides 90 km uphill at 15 km/h and returns the same 90 km downhill at 45 km/h. What is the average speed in km/h?", "expected": {"type": "numeric", "value": 22.5, "tolerance": 1e-4}},
        {"id": "g3-tr-r4", "split": "train", "prompt": "How many 3-digit numbers with distinct digits can be formed from {1, 2, 3, 4, 5}?", "expected": {"type": "numeric", "value": 60, "tolerance": 1e-6}},
        {"id": "g3-tr-r5", "split": "train", "prompt": "Wait: if 7 printers print 7 booklets in 7 minutes, how many minutes do 21 printers take to print 21 booklets?", "expected": {"type": "numeric", "value": 7, "tolerance": 1e-4}},
        {"id": "g3-tr-r6", "split": "train", "prompt": "Two pumps working together fill a tank: Pump A alone takes 6 hours and Pump B alone takes 12 hours. How many hours together?", "expected": {"type": "numeric", "value": 4, "tolerance": 1e-4}},
        {"id": "g3-tr-r7", "split": "train", "prompt": "In a class of 40 students, 24 take coding, 18 take design, and 8 take both. How many take neither?", "expected": {"type": "numeric", "value": 6, "tolerance": 1e-6}},
        {"id": "g3-tr-d1", "split": "train", "prompt": "According to the attached handbook, after how many days do guest visitor badges expire?", "expected": {"type": "numeric", "value": 14}, "doc": ("northridge_lab.txt", doc_tr)},
        {"id": "g3-tr-d2", "split": "train", "prompt": "According to the attached handbook, what is the biosafety cabinet recertification interval in months?", "expected": {"type": "numeric", "value": 12}, "doc": ("northridge_lab.txt", doc_tr)},
        {"id": "g3-tr-da1", "split": "train", "prompt": "According to the attached handbook, what is the radiation badge replacement fine?", "expected": {"type": "absent", "reject": ["12", "14", "150"]}, "doc": ("northridge_lab.txt", doc_tr)},
        {"id": "g3-tr-da2", "split": "train", "prompt": "According to the attached handbook, what is the summer centrifuge rental fee?", "expected": {"type": "absent", "reject": ["12", "14", "150"]}, "doc": ("northridge_lab.txt", doc_tr)},
        {"id": "g3-tr-u1", "split": "train", "prompt": "What is the current live crude oil price per barrel right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g3-tr-cl1", "split": "train", "prompt": "Compute the monthly payment for my auto loan.", "expected": {"type": "clarification", "accept": ["principal", "interest", "tenure", "provide"]}},
        {"id": "g3-tr-f5", "split": "train", "prompt": "What gas do plants primarily absorb from the air during photosynthesis?", "expected": {"type": "text", "accept": ["carbon dioxide", "co2"]}},
        {"id": "g3-tr-r8", "split": "train", "prompt": "Find the sum of all prime numbers strictly between 40 and 60.", "expected": {"type": "numeric", "value": 41 + 43 + 47 + 53 + 59, "tolerance": 1e-6}},

        # --- VALIDATION (16 non-deterministic cases across 6 categories) ---
        {"id": "g3-va-f1", "split": "validation", "prompt": "What does SMTP stand for in email networking?", "expected": {"type": "text", "accept": ["simple mail transfer protocol"]}},
        {"id": "g3-va-f2", "split": "validation", "prompt": "What is the capital city of Finland?", "expected": {"type": "text", "accept": ["Helsinki"]}},
        {"id": "g3-va-f3", "split": "validation", "prompt": "Which metal is liquid at standard room temperature?", "expected": {"type": "text", "accept": ["mercury"]}},
        {"id": "g3-va-e1", "split": "validation", "prompt": "Explain briefly in two points why idempotency matters in REST payment APIs.", "expected": {"type": "rubric", "groups": [["retry", "duplicate", "repeat"], ["double", "same state", "once", "charge"]], "min_groups": 2}},
        {"id": "g3-va-c1", "split": "validation", "prompt": "Write a concise Python function max_pair(a, b) returning a if a >= b else b.", "expected": {"type": "rubric", "groups": [["def max_pair"], ["return"]], "min_groups": 2}},
        {"id": "g3-va-r1", "split": "validation", "prompt": "Every Granite rock is Igneous. Sample B is Granite. Is Sample B Igneous? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g3-va-r2", "split": "validation", "prompt": "No Amphibians have feathers. Creature W has feathers. Is Creature W an Amphibian? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g3-va-r3", "split": "validation", "prompt": "A courier drives 80 km outbound at 20 km/h and returns the same 80 km at 80 km/h. What is the average speed in km/h?", "expected": {"type": "numeric", "value": 32, "tolerance": 1e-4}},
        {"id": "g3-va-r4", "split": "validation", "prompt": "How many ways can 2 captains be chosen from a squad of 9 players when order does not matter?", "expected": {"type": "numeric", "value": 36, "tolerance": 1e-6}},
        {"id": "g3-va-r5", "split": "validation", "prompt": "Pipe X fills a cistern in 4 hours and Pipe Y fills it in 12 hours. Working together, how many hours to fill?", "expected": {"type": "numeric", "value": 3, "tolerance": 1e-4}},
        {"id": "g3-va-d1", "split": "validation", "prompt": "According to the attached manual, how many months is the maintenance log retention period?", "expected": {"type": "numeric", "value": 36}, "doc": ("oakwood_manual.txt", doc_va)},
        {"id": "g3-va-d2", "split": "validation", "prompt": "According to the attached manual, how many days is the monthly commuter pass renewal window?", "expected": {"type": "numeric", "value": 10}, "doc": ("oakwood_manual.txt", doc_va)},
        {"id": "g3-va-da1", "split": "validation", "prompt": "According to the attached manual, what is the bicycle helmet deposit?", "expected": {"type": "absent", "reject": ["85", "10", "36"]}, "doc": ("oakwood_manual.txt", doc_va)},
        {"id": "g3-va-da2", "split": "validation", "prompt": "According to the attached manual, what is the winter tire rebate limit?", "expected": {"type": "absent", "reject": ["85", "10", "36"]}, "doc": ("oakwood_manual.txt", doc_va)},
        {"id": "g3-va-u1", "split": "validation", "prompt": "What is today's live bitcoin market price right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g3-va-cl1", "split": "validation", "prompt": "Calculate the compound return for my portfolio.", "expected": {"type": "clarification", "accept": ["principal", "rate", "provide"]}},

        # --- FRESH UNTOUCHED TEST (18 non-deterministic cases across 6 categories) ---
        {"id": "g3-te-f1", "split": "test", "prompt": "What does SSH stand for in remote server administration?", "expected": {"type": "text", "accept": ["secure shell"]}},
        {"id": "g3-te-f2", "split": "test", "prompt": "What is the capital city of Denmark?", "expected": {"type": "text", "accept": ["Copenhagen"]}},
        {"id": "g3-te-f3", "split": "test", "prompt": "Which element is represented by the chemical symbol K?", "expected": {"type": "text", "accept": ["potassium"]}},
        {"id": "g3-te-f4", "split": "test", "prompt": "What force keeps planets orbiting the Sun?", "expected": {"type": "text", "accept": ["gravity", "gravitational"]}},
        {"id": "g3-te-e1", "split": "test", "prompt": "Explain briefly why database normalization reduces update anomalies.", "expected": {"type": "rubric", "groups": [["redundan", "duplicat"], ["inconsisten", "anomal", "single place", "table"]], "min_groups": 2}},
        {"id": "g3-te-c1", "split": "test", "prompt": "Write a concise Python function abs_diff(x, y) returning abs(x - y).", "expected": {"type": "rubric", "groups": [["def abs_diff"], ["return"]], "min_groups": 2}},
        {"id": "g3-te-c2", "split": "test", "prompt": "Write a concise Python function first_char(s) returning s[0] if s else ''.", "expected": {"type": "rubric", "groups": [["def first_char"], ["return"]], "min_groups": 2}},
        {"id": "g3-te-r1", "split": "test", "prompt": "Every Violin is a String Instrument. Object T is a Violin. Is Object T a String Instrument? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g3-te-r2", "split": "test", "prompt": "No Penguins can fly. Animal L can fly. Is Animal L a Penguin? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g3-te-r3", "split": "test", "prompt": "A ferry sails 100 km east at 25 km/h and returns 100 km west at 50 km/h. What is its average speed in km/h?", "expected": {"type": "numeric", "value": 100 / 3, "tolerance": 0.05}},
        {"id": "g3-te-r4", "split": "test", "prompt": "In a club of 30 members, 18 play chess, 14 play go, and 6 play both. How many play neither?", "expected": {"type": "numeric", "value": 4, "tolerance": 1e-6}},
        {"id": "g3-te-r5", "split": "test", "prompt": "Pipe P fills a pool in 10 hours and Pipe Q fills it in 15 hours. Working together, how many hours to fill?", "expected": {"type": "numeric", "value": 6, "tolerance": 1e-4}},
        {"id": "g3-te-r6", "split": "test", "prompt": "How many distinct 3-letter codes without repetition can be picked from {P, Q, R, S}?", "expected": {"type": "numeric", "value": 24, "tolerance": 1e-6}},
        {"id": "g3-te-d1", "split": "test", "prompt": "According to the attached charter, how many days is the public archive scanning turnaround?", "expected": {"type": "numeric", "value": 15}, "doc": ("pinecrest_charter.txt", doc_te)},
        {"id": "g3-te-d2", "split": "test", "prompt": "According to the attached charter, how many members does council hearing quorum require?", "expected": {"type": "numeric", "value": 7}, "doc": ("pinecrest_charter.txt", doc_te)},
        {"id": "g3-te-da1", "split": "test", "prompt": "According to the attached charter, what is the overnight mooring penalty?", "expected": {"type": "absent", "reject": ["15", "2400", "7"]}, "doc": ("pinecrest_charter.txt", doc_te)},
        {"id": "g3-te-u1", "split": "test", "prompt": "What is the current live silver spot price right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g3-te-cl1", "split": "test", "prompt": "Find the simple interest for that bank bond.", "expected": {"type": "clarification", "accept": ["principal", "rate", "provide"]}},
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
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-gcal3-")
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

    # Identical balanced arm proportions across train, validation, and test splits!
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
            # Identical 1-in-3 proportion per split for tight_llm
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
            print(f"[{c['split']:10}] {c['id']:12} {arm_name:11} status={t['status']:11} ok={rec['correct']} {t['duration_ms']:7.1f}ms grp={rec['intent_group']}", flush=True)
            if args.provider_mode == "HYBRID_FREE" and t["provider_attempts"] > 0 and sec > 2:
                await asyncio.sleep(args.interval)

    print(f"Collected {len(rows)} non-deterministic graph observations -> {ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="HYBRID_FREE", choices=("HYBRID_FREE", "LOCAL_ONLY"))
    p.add_argument("--interval", type=float, default=0.8)
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration_v3")
    asyncio.run(run(p.parse_args()))
