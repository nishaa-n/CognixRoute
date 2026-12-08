"""Collect clean, strictly non-deterministic complete-pipeline observations (v5).

Zero overlap with all prior datasets, benchmarks, and v2-v4 calibration sets.
Asserts `intent.deterministic_intent(prompt) is None` for every case so zero
deterministic parser cases contaminate non-deterministic runtime calibration.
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
        "Northwind 2026 Warehouse Directive.\n"
        "Pallet shrink-wrap fee is INR 185 per bay.\n"
        "Forklift battery inspection interval is 14 days.\n"
        "Hazmat locker seal charge is INR 620, while standard bin seal charge is INR 95.\n"
        "Dock late-arrival penalty is INR 430.\n"
    )
    doc_va = (
        "Harborview 2026 Port Directive.\n"
        "Container crane booking deposit is INR 840 per berth.\n"
        "Pilot boat VHF check window is 45 minutes.\n"
        "Cold-storage plug fee is INR 710, while ambient shed fee is INR 240.\n"
        "Customs seal replacement is INR 160.\n"
    )
    doc_te_a = (
        "Redwood 2026 Foundry Operations Manual.\n"
        "Crucible preheat soak time is 38 minutes.\n"
        "Sand-mold curing humidity ceiling is 52 percent.\n"
        "High-alloy ladle liner fee is INR 920, while cast-iron ladle liner fee is INR 310.\n"
        "Night furnace standby allowance is INR 540.\n"
    )
    doc_te_b = (
        "Clearwater 2026 Hydro Plant Bulletin.\n"
        "Intake screen cleaning cycle is 21 days.\n"
        "Turbine oil viscosity grade is ISO 46.\n"
        "Spillway acoustic telemetry check interval is 6 hours.\n"
        "Peak-season gate guard stipend is INR 480.\n"
    )

    cases = [
        # --- TRAIN (12 new non-det cases) ---
        {"id": "g5-tr-f1", "split": "train", "prompt": "In databases, what does ACID stand for?", "expected": {"type": "text", "accept": ["atomicity"]}},
        {"id": "g5-tr-f2", "split": "train", "prompt": "Which chemical element has the atomic symbol W?", "expected": {"type": "text", "accept": ["tungsten", "wolfram"]}},
        {"id": "g5-tr-c1", "split": "train", "prompt": "Write a short Python function strip_empty(items) removing empty strings.", "expected": {"type": "rubric", "groups": [["def strip_empty"], ["return"]], "min_groups": 2}},
        {"id": "g5-tr-e1", "split": "train", "prompt": "Explain briefly why indexes speed up SQL SELECT lookups on large tables.", "expected": {"type": "rubric", "groups": [["scan", "tree", "btree", "lookup", "sort"], ["faster", "avoid", "row", "seek"]], "min_groups": 2}},
        {"id": "g5-tr-r1", "split": "train", "prompt": "All Blips are Blops, and no Blops are Blups. Can any Blip be a Blup? Answer only yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g5-tr-r2", "split": "train", "prompt": "Moss doubles in area on a rock each day and covers the full rock on day 20. On which day did it cover half the rock?", "expected": {"type": "numeric", "value": 19, "tolerance": 1e-6}},
        {"id": "g5-tr-r3", "split": "train", "prompt": "A jar contains 4 white beads and 2 black beads. You draw without replacement. Can the 5th draw be a black bead if the first 4 draws were white? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g5-tr-d1", "split": "train", "prompt": "According to the attached directive, how many days is the forklift battery inspection interval?", "expected": {"type": "numeric", "value": 14}, "doc": ("northwind_directive.txt", doc_tr)},
        {"id": "g5-tr-d2", "split": "train", "prompt": "According to the attached directive, what is the standard bin seal charge in INR?", "expected": {"type": "numeric", "value": 95}, "doc": ("northwind_directive.txt", doc_tr)},
        {"id": "g5-tr-da1", "split": "train", "prompt": "According to the attached directive, what is the rail siding overnight tariff?", "expected": {"type": "absent", "reject": ["185", "14", "620", "95", "430"]}, "doc": ("northwind_directive.txt", doc_tr)},
        {"id": "g5-tr-u1", "split": "train", "prompt": "What is the live temperature in Oslo right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g5-tr-cl1", "split": "train", "prompt": "Compute the monthly lease installment for that vehicle.", "expected": {"type": "clarification", "accept": ["price", "term", "rate", "provide", "details"]}},

        # --- VALIDATION (10 new non-det cases) ---
        {"id": "g5-va-f1", "split": "validation", "prompt": "In web security, what does CSRF stand for?", "expected": {"type": "text", "accept": ["cross-site request forgery", "cross site request forgery"]}},
        {"id": "g5-va-c1", "split": "validation", "prompt": "Write a concise Python function chunk_two(xs) splitting list xs into pairs.", "expected": {"type": "rubric", "groups": [["def chunk_two"], ["return"]], "min_groups": 2}},
        {"id": "g5-va-e1", "split": "validation", "prompt": "Explain briefly why salted password hashes defend against precomputed rainbow tables.", "expected": {"type": "rubric", "groups": [["unique", "random", "salt"], ["precomput", "rainbow", "hash"]], "min_groups": 2}},
        {"id": "g5-va-r1", "split": "validation", "prompt": "All Flims are Flams, and all Flams are Floms. Does it follow that all Floms are Flims? Answer only yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g5-va-r2", "split": "validation", "prompt": "Together a wrench and a socket cost 130 dollars. The wrench costs 100 dollars more than the socket. What does the socket cost?", "expected": {"type": "numeric", "value": 15, "tolerance": 1e-6}},
        {"id": "g5-va-d1", "split": "validation", "prompt": "According to the attached directive, how many minutes is the pilot boat VHF check window?", "expected": {"type": "numeric", "value": 45}, "doc": ("harborview_directive.txt", doc_va)},
        {"id": "g5-va-d2", "split": "validation", "prompt": "According to the attached directive, what is the ambient shed fee in INR?", "expected": {"type": "numeric", "value": 240}, "doc": ("harborview_directive.txt", doc_va)},
        {"id": "g5-va-da1", "split": "validation", "prompt": "According to the attached directive, what is the tugboat drydock bond?", "expected": {"type": "absent", "reject": ["840", "45", "710", "240", "160"]}, "doc": ("harborview_directive.txt", doc_va)},
        {"id": "g5-va-u1", "split": "validation", "prompt": "What is the live spot price of Brent crude oil right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g5-va-cl1", "split": "validation", "prompt": "Calculate the kinetic energy for my moving cart.", "expected": {"type": "clarification", "accept": ["mass", "velocity", "speed", "provide"]}},

        # --- FRESH UNTOUCHED TEST (32 strictly non-deterministic cases -> ~75 rows across arms) ---
        {"id": "g5-te-f1", "split": "test", "prompt": "In distributed systems, what does RPC stand for?", "expected": {"type": "text", "accept": ["remote procedure call"]}},
        {"id": "g5-te-f2", "split": "test", "prompt": "Which planet in our solar system is famous for its prominent icy ring system?", "expected": {"type": "text", "accept": ["saturn"]}},
        {"id": "g5-te-f3", "split": "test", "prompt": "What is the capital city of Croatia?", "expected": {"type": "text", "accept": ["zagreb"]}},
        {"id": "g5-te-f4", "split": "test", "prompt": "In cryptography, what does HMAC stand for?", "expected": {"type": "text", "accept": ["hash-based message authentication code", "keyed-hash message authentication code"]}},
        {"id": "g5-te-f5", "split": "test", "prompt": "Name the data structure that follows First-In, First-Out (FIFO) ordering.", "expected": {"type": "text", "accept": ["queue"]}},
        {"id": "g5-te-c1", "split": "test", "prompt": "Write a concise Python function first_even(nums) returning the first even integer or None.", "expected": {"type": "rubric", "groups": [["def first_even"], ["return"]], "min_groups": 2}},
        {"id": "g5-te-c2", "split": "test", "prompt": "Write a concise Python function invert_pairs(d) swapping keys and values in a dict.", "expected": {"type": "rubric", "groups": [["def invert_pairs"], ["return"]], "min_groups": 2}},
        {"id": "g5-te-c3", "split": "test", "prompt": "Write a concise SQL query counting rows per department_id from table staff.", "expected": {"type": "rubric", "groups": [["select", "count"], ["from", "staff"], ["group by"]], "min_groups": 3}},
        {"id": "g5-te-e1", "split": "test", "prompt": "Explain briefly why exponential backoff with jitter prevents thundering herd retries.", "expected": {"type": "rubric", "groups": [["spread", "random", "collision", "simultaneous", "burst"], ["delay", "wait", "retry", "overload"]], "min_groups": 2}},
        {"id": "g5-te-e2", "split": "test", "prompt": "Explain briefly why content-addressed storage enables safe deduplication.", "expected": {"type": "rubric", "groups": [["hash", "digest", "content"], ["identical", "duplicate", "same", "immutable"]], "min_groups": 2}},
        {"id": "g5-te-e3", "split": "test", "prompt": "Explain briefly why monotonic clocks are preferred over wall clocks for measuring elapsed latency.", "expected": {"type": "rubric", "groups": [["ntp", "adjust", "jump", "wall", "backwards"], ["steady", "monotonic", "forward", "increase"]], "min_groups": 2}},
        {"id": "g5-te-e4", "split": "test", "prompt": "Explain briefly why connection keep-alive reduces HTTP tail latency for repeated calls.", "expected": {"type": "rubric", "groups": [["tcp", "tls", "handshake", "socket"], ["reuse", "open", "avoid", "persis"]], "min_groups": 2}},
        {"id": "g5-te-r1", "split": "test", "prompt": "A fair coin is flipped twice and you are told the first flip is Heads. What is the probability as a simplified fraction that both flips are Heads?", "expected": {"type": "text", "accept": ["1/2", "0.5"]}},
        {"id": "g5-te-r2", "split": "test", "prompt": "Duckweed doubles across a lagoon every day and covers the full lagoon on day 36. On which day was half the lagoon covered?", "expected": {"type": "numeric", "value": 35, "tolerance": 1e-6}},
        {"id": "g5-te-r3", "split": "test", "prompt": "Together a mug and a saucer cost USD 4.40. The mug costs USD 4.00 more than the saucer. How many cents does the saucer cost?", "expected": {"type": "numeric", "value": 20, "tolerance": 1e-6}},
        {"id": "g5-te-r4", "split": "test", "prompt": "If all Verns are Vorns, and no Vorns are Vurns, can any Vern be a Vurn? Answer only yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g5-te-r5", "split": "test", "prompt": "If some Rets are Rots, and all Rots are Ruts, does it logically follow that some Rets are Ruts? Answer only yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g5-te-r6", "split": "test", "prompt": "Four hikers cross a bridge in daylight together: is it possible for the slowest hiker to arrive first? Wait: no rules prevent anyone passing. Ignoring riddles, if everyone finishes in strictly opposite order of shoe size, can two people share exact finish rank with zero ties allowed? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g5-te-r7", "split": "test", "prompt": "Two fair six-sided dice are rolled and at least one shows a 6. In the 11 equally likely outcomes with at least one 6, how many outcomes have both dice showing 6?", "expected": {"type": "numeric", "value": 1, "tolerance": 1e-6}},
        {"id": "g5-te-r8", "split": "test", "prompt": "If every circle on card K is blue, and triangle T is green, must triangle T be on card K? Answer only yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g5-te-r9", "split": "test", "prompt": "A train leaves station A on an exact 1-hour schedule and never accelerates early. Does doubling passenger luggage weight violate the conservation of momentum law? Wait: answer purely yes or no whether conservation of momentum holds in an isolated collision with no external impulse.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g5-te-d1", "split": "test", "prompt": "According to the attached manual, how many minutes is the crucible preheat soak time?", "expected": {"type": "numeric", "value": 38}, "doc": ("redwood_manual.txt", doc_te_a)},
        {"id": "g5-te-d2", "split": "test", "prompt": "According to the attached manual, what is the night furnace standby allowance in INR?", "expected": {"type": "numeric", "value": 540}, "doc": ("redwood_manual.txt", doc_te_a)},
        {"id": "g5-te-d3", "split": "test", "prompt": "According to the attached manual, what is the cast-iron ladle liner fee in INR?", "expected": {"type": "numeric", "value": 310}, "doc": ("redwood_manual.txt", doc_te_a)},
        {"id": "g5-te-d4", "split": "test", "prompt": "According to the attached bulletin, how many days is the intake screen cleaning cycle?", "expected": {"type": "numeric", "value": 21}, "doc": ("clearwater_bulletin.txt", doc_te_b)},
        {"id": "g5-te-d5", "split": "test", "prompt": "According to the attached bulletin, what is the peak-season gate guard stipend in INR?", "expected": {"type": "numeric", "value": 480}, "doc": ("clearwater_bulletin.txt", doc_te_b)},
        {"id": "g5-te-da1", "split": "test", "prompt": "According to the attached manual, what is the titanium slag disposal rebate?", "expected": {"type": "absent", "reject": ["38", "52", "920", "310", "540"]}, "doc": ("redwood_manual.txt", doc_te_a)},
        {"id": "g5-te-da2", "split": "test", "prompt": "According to the attached bulletin, what is the reservoir silt dredging surcharge?", "expected": {"type": "absent", "reject": ["21", "46", "6", "480"]}, "doc": ("clearwater_bulletin.txt", doc_te_b)},
        {"id": "g5-te-u1", "split": "test", "prompt": "What is the live current exchange rate of the Japanese yen against USD right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g5-te-u2", "split": "test", "prompt": "What is the live air quality index in Tokyo right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g5-te-cl1", "split": "test", "prompt": "Compute the monthly mortgage payment for that apartment.", "expected": {"type": "clarification", "accept": ["principal", "loan", "rate", "term", "provide"]}},
        {"id": "g5-te-cl2", "split": "test", "prompt": "Describe what is visible in my uploaded radiograph. No image was attached.", "expected": {"type": "clarification", "accept": ["upload", "attach", "image", "provide"]}},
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
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-gcal5-")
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
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration_v5")
    asyncio.run(run(p.parse_args()))
