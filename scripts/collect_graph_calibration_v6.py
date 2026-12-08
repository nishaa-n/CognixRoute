"""Collect clean, strictly non-deterministic complete-pipeline observations (v6).

Zero overlap with all prior datasets, benchmarks, and v2-v5 calibration sets.
Asserts `intent.classify(...)['group'] != 'deterministic'` for every prompt.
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
    doc_tr = (
        "Ironworks 2026 Smelter Bulletin.\n"
        "Slag bucket lining fee is INR 390.\n"
        "Ladle preheat cycle duration is 27 minutes.\n"
        "Primary crane wire inspection fee is INR 740, while secondary hoist check fee is INR 195.\n"
    )
    doc_va = (
        "Seawall 2026 Dockyard Standard.\n"
        "Barge berth overnight tariff is INR 880.\n"
        "Tide gauge calibration period is 19 days.\n"
        "High-tonnage winch deposit is INR 630, while hand-winch deposit is INR 145.\n"
    )
    doc_te_1 = (
        "GlacierPeak 2026 Tunnel Operations Note.\n"
        "Ventilation fan bearing grease interval is 16 days.\n"
        "Tunnel lighting backup switchover delay is 9 seconds.\n"
        "Heavy loader wheel chock levy is INR 490, while utility cart chock levy is INR 115.\n"
        "Portal watchroom night stipend is INR 350.\n"
    )
    doc_te_2 = (
        "MesaVerde 2026 Solar Microgrid Note.\n"
        "Combiner box thermal scan period is 28 days.\n"
        "Battery bank coolant flow floor is 14 liters per minute.\n"
        "Grid-tie breaker audit fee is INR 820, while shed-tie breaker audit fee is INR 265.\n"
        "Substation dust-wash allowance is INR 410.\n"
    )

    cases = [
        # --- TRAIN (8 fresh non-det) ---
        {"id": "g6-tr-f1", "split": "train", "prompt": "What does DNS stand for in internet networking?", "expected": {"type": "text", "accept": ["domain name system"]}},
        {"id": "g6-tr-c1", "split": "train", "prompt": "Write a short Python function drop_none(items) filtering out None values.", "expected": {"type": "rubric", "groups": [["def drop_none"], ["return"]], "min_groups": 2}},
        {"id": "g6-tr-e1", "split": "train", "prompt": "Explain briefly why immutable tuples can be dictionary keys while lists cannot.", "expected": {"type": "rubric", "groups": [["hash", "hashable"], ["mutab", "chang", "unhash"]], "min_groups": 2}},
        {"id": "g6-tr-r1", "split": "train", "prompt": "All Krons are Krens, and no Krens are Krins. Can any Kron be a Krin? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g6-tr-d1", "split": "train", "prompt": "According to the attached bulletin, how many minutes is the ladle preheat cycle duration?", "expected": {"type": "numeric", "value": 27}, "doc": ("ironworks.txt", doc_tr)},
        {"id": "g6-tr-da1", "split": "train", "prompt": "According to the attached bulletin, what is the blast-furnace rail toll?", "expected": {"type": "absent", "reject": ["390", "27", "740", "195"]}, "doc": ("ironworks.txt", doc_tr)},
        {"id": "g6-tr-u1", "split": "train", "prompt": "What is the live air pressure in Zurich right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g6-tr-cl1", "split": "train", "prompt": "Compute the depreciated book value for that tractor.", "expected": {"type": "clarification", "accept": ["cost", "value", "rate", "life", "provide"]}},

        # --- VALIDATION (10 fresh non-det) ---
        {"id": "g6-va-f1", "split": "validation", "prompt": "What does BGP stand for in internet routing?", "expected": {"type": "text", "accept": ["border gateway protocol"]}},
        {"id": "g6-va-f2", "split": "validation", "prompt": "What is the capital city of Uruguay?", "expected": {"type": "text", "accept": ["montevideo"]}},
        {"id": "g6-va-c1", "split": "validation", "prompt": "Write a concise Python function mean_or_zero(vals) returning average or 0 if empty.", "expected": {"type": "rubric", "groups": [["def mean_or_zero"], ["return"]], "min_groups": 2}},
        {"id": "g6-va-e1", "split": "validation", "prompt": "Explain briefly why content delivery networks cache static assets near end users.", "expected": {"type": "rubric", "groups": [["latency", "distance", "closer", "edge"], ["cache", "band", "load", "origin"]], "min_groups": 2}},
        {"id": "g6-va-r1", "split": "validation", "prompt": "Some Ploms are Plums, and all Plums are Plams. Must some Ploms be Plams? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g6-va-r2", "split": "validation", "prompt": "Water hyacinth doubles daily on a reservoir and covers the full reservoir on day 40. On which day did it cover one-half of the reservoir?", "expected": {"type": "numeric", "value": 39, "tolerance": 1e-6}},
        {"id": "g6-va-d1", "split": "validation", "prompt": "According to the attached standard, how many days is the tide gauge calibration period?", "expected": {"type": "numeric", "value": 19}, "doc": ("seawall.txt", doc_va)},
        {"id": "g6-va-da1", "split": "validation", "prompt": "According to the attached standard, what is the drydock salvage bond?", "expected": {"type": "absent", "reject": ["880", "19", "630", "145"]}, "doc": ("seawall.txt", doc_va)},
        {"id": "g6-va-u1", "split": "validation", "prompt": "What is the live spot price of palladium metal right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g6-va-cl1", "split": "validation", "prompt": "Determine the shipping freight fee for this crate.", "expected": {"type": "clarification", "accept": ["weight", "destination", "origin", "rate", "provide"]}},

        # --- FRESH UNTOUCHED TEST (40 non-det cases -> ~94 test observations across arms) ---
        {"id": "g6-te-f1", "split": "test", "prompt": "In operating systems, what does FIFO stand for?", "expected": {"type": "text", "accept": ["first in, first out", "first-in, first-out", "first in first out"]}},
        {"id": "g6-te-f2", "split": "test", "prompt": "What is the capital city of Latvia?", "expected": {"type": "text", "accept": ["riga"]}},
        {"id": "g6-te-f3", "split": "test", "prompt": "In databases, what does MVCC stand for?", "expected": {"type": "text", "accept": ["multiversion concurrency control", "multi-version concurrency control"]}},
        {"id": "g6-te-f4", "split": "test", "prompt": "Which chemical element has the atomic symbol Au?", "expected": {"type": "text", "accept": ["gold"]}},
        {"id": "g6-te-f5", "split": "test", "prompt": "Name the sorting algorithm that repeatedly selects the pivot and partitions subarrays in average O(n log n) time.", "expected": {"type": "text", "accept": ["quicksort", "quick sort"]}},
        {"id": "g6-te-f6", "split": "test", "prompt": "In networking, what does MTU stand for?", "expected": {"type": "text", "accept": ["maximum transmission unit"]}},
        {"id": "g6-te-f7", "split": "test", "prompt": "What is the capital city of Estonia?", "expected": {"type": "text", "accept": ["tallinn"]}},
        {"id": "g6-te-c1", "split": "test", "prompt": "Write a concise Python function count_truthy(xs) counting truthy elements.", "expected": {"type": "rubric", "groups": [["def count_truthy"], ["return"]], "min_groups": 2}},
        {"id": "g6-te-c2", "split": "test", "prompt": "Write a concise Python function merge_dicts(a, b) returning a new merged dict.", "expected": {"type": "rubric", "groups": [["def merge_dicts"], ["return"]], "min_groups": 2}},
        {"id": "g6-te-c3", "split": "test", "prompt": "Write a concise SQL query selecting distinct country values from customers sorted alphabetically.", "expected": {"type": "rubric", "groups": [["select", "distinct"], ["from", "customers"], ["order by"]], "min_groups": 3}},
        {"id": "g6-te-c4", "split": "test", "prompt": "Write a concise Python function is_palindrome(s) ignoring case.", "expected": {"type": "rubric", "groups": [["def is_palindrome"], ["return"]], "min_groups": 2}},
        {"id": "g6-te-e1", "split": "test", "prompt": "Explain briefly why idempotency keys prevent duplicate payment charges during network retries.", "expected": {"type": "rubric", "groups": [["retry", "duplicate", "same"], ["once", "idempoten", "key", "record"]], "min_groups": 2}},
        {"id": "g6-te-e2", "split": "test", "prompt": "Explain briefly why write-ahead logging protects transactional databases against sudden power loss.", "expected": {"type": "rubric", "groups": [["disk", "log", "before", "flush"], ["crash", "recover", "replay", "atomic"]], "min_groups": 2}},
        {"id": "g6-te-e3", "split": "test", "prompt": "Explain briefly why read replicas scale read-heavy database workloads without overloading the primary.", "expected": {"type": "rubric", "groups": [["replica", "copy", "secondary"], ["primary", "read", "route", "offload"]], "min_groups": 2}},
        {"id": "g6-te-e4", "split": "test", "prompt": "Explain briefly why circuit breakers protect upstream services during partial outages.", "expected": {"type": "rubric", "groups": [["fail", "open", "short"], ["cascade", "recover", "load", "timeout"]], "min_groups": 2}},
        {"id": "g6-te-r1", "split": "test", "prompt": "All Zefs are Zofs, and no Zofs are Zufs. Can any Zef be a Zuf? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g6-te-r2", "split": "test", "prompt": "Together a compass and a protractor cost 22 dollars. The compass costs 20 dollars more than the protractor. How many dollars does the protractor cost?", "expected": {"type": "numeric", "value": 1, "tolerance": 1e-6}},
        {"id": "g6-te-r3", "split": "test", "prompt": "Ivy grows to double its area daily on a fence and covers 100 percent on day 32. On which day did it cover 50 percent?", "expected": {"type": "numeric", "value": 31, "tolerance": 1e-6}},
        {"id": "g6-te-r4", "split": "test", "prompt": "If some Trots are Trats, and all Trats are Trets, must some Trots be Trets? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g6-te-r5", "split": "test", "prompt": "A fair coin is tossed three times and the first two tosses are Heads. Ignoring gambler fallacies, what is the probability as a simplified fraction that all three tosses are Heads?", "expected": {"type": "text", "accept": ["1/2", "0.5"]}},
        {"id": "g6-te-r6", "split": "test", "prompt": "If all Nibs are Nabs, and all Nabs are Nobs, must all Nobs be Nibs? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g6-te-r7", "split": "test", "prompt": "A jar holds 5 green tokens and 1 gold token. Draws occur without replacement. Could the 6th draw possibly be gold if the first 5 draws are green? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g6-te-r8", "split": "test", "prompt": "Together a scarf and a pin cost 52 dollars. The scarf costs 50 dollars more than the pin. How many dollars does the pin cost?", "expected": {"type": "numeric", "value": 1, "tolerance": 1e-6}},
        {"id": "g6-te-r9", "split": "test", "prompt": "Suppose card M contains only red squares, and shape S is a yellow square. Could shape S be on card M? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g6-te-r10", "split": "test", "prompt": "Two standard dice are rolled; the first die shows 4. What is the probability as a simplified fraction that the sum equals 7?", "expected": {"type": "text", "accept": ["1/6", "0.166"]}},
        {"id": "g6-te-d1", "split": "test", "prompt": "According to the attached note, how many days is the ventilation fan bearing grease interval?", "expected": {"type": "numeric", "value": 16}, "doc": ("glacier_note.txt", doc_te_1)},
        {"id": "g6-te-d2", "split": "test", "prompt": "According to the attached note, what is the tunnel lighting backup switchover delay in seconds?", "expected": {"type": "numeric", "value": 9}, "doc": ("glacier_note.txt", doc_te_1)},
        {"id": "g6-te-d3", "split": "test", "prompt": "According to the attached note, what is the portal watchroom night stipend in INR?", "expected": {"type": "numeric", "value": 350}, "doc": ("glacier_note.txt", doc_te_1)},
        {"id": "g6-te-d4", "split": "test", "prompt": "According to the attached note, what is the utility cart chock levy in INR?", "expected": {"type": "numeric", "value": 115}, "doc": ("glacier_note.txt", doc_te_1)},
        {"id": "g6-te-d5", "split": "test", "prompt": "According to the attached note, how many days is the combiner box thermal scan period?", "expected": {"type": "numeric", "value": 28}, "doc": ("mesaverde_note.txt", doc_te_2)},
        {"id": "g6-te-d6", "split": "test", "prompt": "According to the attached note, what is the substation dust-wash allowance in INR?", "expected": {"type": "numeric", "value": 410}, "doc": ("mesaverde_note.txt", doc_te_2)},
        {"id": "g6-te-d7", "split": "test", "prompt": "According to the attached note, what is the shed-tie breaker audit fee in INR?", "expected": {"type": "numeric", "value": 265}, "doc": ("mesaverde_note.txt", doc_te_2)},
        {"id": "g6-te-da1", "split": "test", "prompt": "According to the attached note, what is the avalanche siren battery surcharge?", "expected": {"type": "absent", "reject": ["16", "9", "490", "115", "350"]}, "doc": ("glacier_note.txt", doc_te_1)},
        {"id": "g6-te-da2", "split": "test", "prompt": "According to the attached note, what is the solar inverter copper rebate?", "expected": {"type": "absent", "reject": ["28", "14", "820", "265", "410"]}, "doc": ("mesaverde_note.txt", doc_te_2)},
        {"id": "g6-te-u1", "split": "test", "prompt": "What is the live humidity in Seoul right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g6-te-u2", "split": "test", "prompt": "What is the live share price of Alphabet right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g6-te-u3", "split": "test", "prompt": "What is the live spot exchange rate of the Swiss franc today?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g6-te-cl1", "split": "test", "prompt": "Compute the final customs duty for that shipment.", "expected": {"type": "clarification", "accept": ["value", "rate", "country", "category", "provide"]}},
        {"id": "g6-te-cl2", "split": "test", "prompt": "Summarize the attached spreadsheet. No file was attached.", "expected": {"type": "clarification", "accept": ["upload", "attach", "file", "provide"]}},
        {"id": "g6-te-cl3", "split": "test", "prompt": "Analyze what is shown in the uploaded circuit diagram. Nothing was uploaded.", "expected": {"type": "clarification", "accept": ["upload", "attach", "diagram", "image", "provide"]}},
    ]
    return cases


def verify_clean(cases):
    from backend.app import intent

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
        ROOT / "docs/results/graph_calibration_v4/cases.json",
        ROOT / "docs/results/graph_calibration_v5/cases.json",
    ]:
        if p.exists():
            for row in json.loads(p.read_text()):
                if row.get("prompt"):
                    known.add(norm(row["prompt"]))

    overlap = [c["id"] for c in cases if norm(c["prompt"]) in known]
    assert not overlap, f"Overlap with existing datasets/benchmarks: {overlap}"

    det_leaks = []
    for c in cases:
        a = intent.classify(c["prompt"], attachments=([{"mime": "text/plain"}] if "doc" in c else []))
        if a["group"] == "deterministic":
            det_leaks.append((c["id"], a["intent"]))
    assert not det_leaks, f"Deterministic parser intercepted non-deterministic prompts: {det_leaks}"


async def run(args):
    from backend.app.configuration import load_environment
    load_environment()
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-gcal6-")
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
    verify_clean(cases)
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
            print(f"[{c['split']:10}] {c['id']:10} {arm_name:11} status={t['status']:11} ok={rec['correct']} {t['duration_ms']:7.1f}ms grp={rec['intent_group']}", flush=True)
            if args.provider_mode == "HYBRID_FREE" and t["provider_attempts"] > 0 and sec > 2:
                await asyncio.sleep(args.interval)

    print(f"Collected {len(rows)} clean non-deterministic graph observations -> {ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="HYBRID_FREE", choices=("HYBRID_FREE", "LOCAL_ONLY"))
    p.add_argument("--interval", type=float, default=0.8)
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration_v6")
    asyncio.run(run(p.parse_args()))
