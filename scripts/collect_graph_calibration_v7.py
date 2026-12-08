"""Collect clean, post-fix non-deterministic complete-pipeline observations (v7).

Collected AFTER evidence_answer DOC_QUALIFIERS fix and StopExecution failure=1.0 fix.
Zero overlap with all prior datasets, benchmarks, and v2-v6 calibration sets.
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
    doc_tr_1 = (
        "Silverpine 2026 Logistics Protocol.\n"
        "Cold-box Gel Pack replacement fee is INR 215.\n"
        "Forklift Annual Brakes Audit interval is 32 days.\n"
        "Express bonded courier fee is INR 780, while economy courier fee is INR 260.\n"
        "Late yard gate fee is INR 490.\n"
    )
    doc_va_1 = (
        "Oakridge 2026 Data Center Protocol.\n"
        "Server rack floor tile torque check interval is 44 days.\n"
        "UPS battery bank room ceiling temperature is 23 degrees Celsius.\n"
        "Primary fiber patch fee is INR 640, while backup patch fee is INR 175.\n"
        "Biometric badge replacement fee is INR 310.\n"
    )
    doc_te_1 = (
        "Mariner 2026 Shipyard Operating Bulletin.\n"
        "Drydock bilge pump check interval is 15 days.\n"
        "Hull ultrasound scan cycle is 60 days.\n"
        "Welder arc shield stipend is INR 520, while helper apron stipend is INR 190.\n"
        "Night mooring launch fee is INR 830.\n"
    )
    doc_te_2 = (
        "Solstice 2026 Bakery Supply Directive.\n"
        "Flour silo moisture gauge interval is 12 days.\n"
        "Deck oven thermostat check window is 48 hours.\n"
        "Chilled van route levy is INR 670, while dry van route levy is INR 235.\n"
        "Cleanroom hairnet pack allotment is INR 140.\n"
    )

    cases = [
        # --- TRAIN (20 new post-fix non-det cases) ---
        {"id": "g7-tr-f1", "split": "train", "prompt": "In computer science, what does CRUD stand for?", "expected": {"type": "text", "accept": ["create", "read", "update", "delete"]}},
        {"id": "g7-tr-f2", "split": "train", "prompt": "What is the capital city of Lithuania?", "expected": {"type": "text", "accept": ["vilnius"]}},
        {"id": "g7-tr-f3", "split": "train", "prompt": "Which chemical element has the atomic symbol Fe?", "expected": {"type": "text", "accept": ["iron"]}},
        {"id": "g7-tr-c1", "split": "train", "prompt": "Write a concise Python function max_or_none(nums) returning max(nums) if nums else None.", "expected": {"type": "rubric", "groups": [["def max_or_none"], ["return"]], "min_groups": 2}},
        {"id": "g7-tr-c2", "split": "train", "prompt": "Write a concise SQL query selecting top 5 rows from orders ordered by created_at descending.", "expected": {"type": "rubric", "groups": [["select"], ["from", "orders"], ["order by"]], "min_groups": 3}},
        {"id": "g7-tr-e1", "split": "train", "prompt": "Explain briefly why Bloom filters can give false positives but never false negatives.", "expected": {"type": "rubric", "groups": [["hash", "bit"], ["collide", "absent", "zero", "false positive"]], "min_groups": 2}},
        {"id": "g7-tr-e2", "split": "train", "prompt": "Explain briefly why read-only replicas cannot accept direct write transactions cleanly.", "expected": {"type": "rubric", "groups": [["primary", "leader", "conflict", "diverg"], ["write", "replica", "consist"]], "min_groups": 2}},
        {"id": "g7-tr-r1", "split": "train", "prompt": "All Braks are Breks, and no Breks are Briks. Can any Brak be a Brik? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g7-tr-r2", "split": "train", "prompt": "Together a lamp and a shade cost 62 dollars. The lamp costs 60 dollars more than the shade. What does the shade cost?", "expected": {"type": "numeric", "value": 1, "tolerance": 1e-6}},
        {"id": "g7-tr-r3", "split": "train", "prompt": "Bacteria double daily in a Petri dish and fill the dish completely on day 18. On which day was half the dish filled?", "expected": {"type": "numeric", "value": 17, "tolerance": 1e-6}},
        {"id": "g7-tr-r4", "split": "train", "prompt": "Some Gloms are Glums, and all Glums are Glams. Must some Gloms be Glams? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g7-tr-r5", "split": "train", "prompt": "Two standard coins are tossed and the first shows Tails. What is the probability as a simplified fraction that both tosses show Tails?", "expected": {"type": "text", "accept": ["1/2", "0.5"]}},
        {"id": "g7-tr-d1", "split": "train", "prompt": "According to the attached protocol, what is the cold-box gel pack replacement fee in INR?", "expected": {"type": "numeric", "value": 215}, "doc": ("silverpine_protocol.txt", doc_tr_1)},
        {"id": "g7-tr-d2", "split": "train", "prompt": "According to the attached protocol, how many days is the forklift annual brakes audit interval?", "expected": {"type": "numeric", "value": 32}, "doc": ("silverpine_protocol.txt", doc_tr_1)},
        {"id": "g7-tr-d3", "split": "train", "prompt": "According to the attached protocol, what is the economy courier fee in INR?", "expected": {"type": "numeric", "value": 260}, "doc": ("silverpine_protocol.txt", doc_tr_1)},
        {"id": "g7-tr-da1", "split": "train", "prompt": "According to the attached protocol, what is the diesel tank cleaning surcharge?", "expected": {"type": "absent", "reject": ["215", "32", "780", "260", "490"]}, "doc": ("silverpine_protocol.txt", doc_tr_1)},
        {"id": "g7-tr-da2", "split": "train", "prompt": "According to the attached protocol, what is the dock crane operator hazard bonus?", "expected": {"type": "absent", "reject": ["215", "32", "780", "260", "490"]}, "doc": ("silverpine_protocol.txt", doc_tr_1)},
        {"id": "g7-tr-u1", "split": "train", "prompt": "What is the live wind speed in Reykjavik right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-tr-u2", "split": "train", "prompt": "What is the live spot price of nickel per ton right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-tr-cl1", "split": "train", "prompt": "Calculate the warehouse pallet storage invoice for that cargo.", "expected": {"type": "clarification", "accept": ["duration", "days", "rate", "pallets", "provide"]}},

        # --- VALIDATION (16 new post-fix non-det cases) ---
        {"id": "g7-va-f1", "split": "validation", "prompt": "In operating systems, what does POSIX stand for? Wait no: in networking, what does CIDR stand for?", "expected": {"type": "text", "accept": ["classless inter-domain routing", "classless inter domain routing"]}},
        {"id": "g7-va-f2", "split": "validation", "prompt": "What is the capital city of Slovakia?", "expected": {"type": "text", "accept": ["bratislava"]}},
        {"id": "g7-va-c1", "split": "validation", "prompt": "Write a concise Python function dedupe_keep_order(seq) preserving first-seen order.", "expected": {"type": "rubric", "groups": [["def dedupe_keep_order"], ["return"]], "min_groups": 2}},
        {"id": "g7-va-e1", "split": "validation", "prompt": "Explain briefly why ACID durability uses non-volatile write-ahead logs.", "expected": {"type": "rubric", "groups": [["disk", "persist", "log", "non-volatile"], ["crash", "recover", "commit"]], "min_groups": 2}},
        {"id": "g7-va-r1", "split": "validation", "prompt": "All Zibs are Zobs, and no Zobs are Zubs. Can any Zib be a Zub? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g7-va-r2", "split": "validation", "prompt": "Together a thermos and a lid cost 33 dollars. The thermos costs 30 dollars more than the lid. How much does the lid cost?", "expected": {"type": "numeric", "value": 1.5, "tolerance": 1e-6}},
        {"id": "g7-va-r3", "split": "validation", "prompt": "Mold doubles daily on a slice of bread and covers the slice on day 14. On which day did it cover one-half of the slice?", "expected": {"type": "numeric", "value": 13, "tolerance": 1e-6}},
        {"id": "g7-va-r4", "split": "validation", "prompt": "If all Plets are Plots, and all Plots are Pluts, must all Pluts be Plets? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g7-va-d1", "split": "validation", "prompt": "According to the attached protocol, how many days is the server rack floor tile torque check interval?", "expected": {"type": "numeric", "value": 44}, "doc": ("oakridge_protocol.txt", doc_va_1)},
        {"id": "g7-va-d2", "split": "validation", "prompt": "According to the attached protocol, what is the biometric badge replacement fee in INR?", "expected": {"type": "numeric", "value": 310}, "doc": ("oakridge_protocol.txt", doc_va_1)},
        {"id": "g7-va-d3", "split": "validation", "prompt": "According to the attached protocol, what is the backup patch fee in INR?", "expected": {"type": "numeric", "value": 175}, "doc": ("oakridge_protocol.txt", doc_va_1)},
        {"id": "g7-va-da1", "split": "validation", "prompt": "According to the attached protocol, what is the chiller coolant tank annual levy?", "expected": {"type": "absent", "reject": ["44", "23", "640", "175", "310"]}, "doc": ("oakridge_protocol.txt", doc_va_1)},
        {"id": "g7-va-da2", "split": "validation", "prompt": "According to the attached protocol, what is the rooftop generator diesel allowance?", "expected": {"type": "absent", "reject": ["44", "23", "640", "175", "310"]}, "doc": ("oakridge_protocol.txt", doc_va_1)},
        {"id": "g7-va-u1", "split": "validation", "prompt": "What is the live share price of Netflix right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-va-u2", "split": "validation", "prompt": "What is the live rainfall reading in Manaus right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-va-cl1", "split": "validation", "prompt": "Compute the monthly car financing payment for that vehicle.", "expected": {"type": "clarification", "accept": ["price", "principal", "rate", "term", "months", "provide"]}},

        # --- FRESH UNTOUCHED TEST (34 post-fix non-det cases -> ~80 test executions) ---
        {"id": "g7-te-f1", "split": "test", "prompt": "In cryptography, what does AEAD stand for?", "expected": {"type": "text", "accept": ["authenticated encryption with associated data"]}},
        {"id": "g7-te-f2", "split": "test", "prompt": "What is the capital city of Slovenia?", "expected": {"type": "text", "accept": ["ljubljana"]}},
        {"id": "g7-te-f3", "split": "test", "prompt": "Which chemical element has the atomic symbol Ag?", "expected": {"type": "text", "accept": ["silver"]}},
        {"id": "g7-te-f4", "split": "test", "prompt": "In databases, what does WAL stand for?", "expected": {"type": "text", "accept": ["write-ahead log", "write ahead log", "write-ahead logging"]}},
        {"id": "g7-te-f5", "split": "test", "prompt": "Name the data structure supporting Last-In, First-Out (LIFO) semantics.", "expected": {"type": "text", "accept": ["stack"]}},
        {"id": "g7-te-c1", "split": "test", "prompt": "Write a concise Python function clamp_range(val, lo, hi) clamping val to [lo, hi].", "expected": {"type": "rubric", "groups": [["def clamp_range"], ["return"]], "min_groups": 2}},
        {"id": "g7-te-c2", "split": "test", "prompt": "Write a concise Python function word_counts(text) returning lowercase word frequency dict.", "expected": {"type": "rubric", "groups": [["def word_counts"], ["return"]], "min_groups": 2}},
        {"id": "g7-te-c3", "split": "test", "prompt": "Write a concise SQL query summing amount per customer_id from invoices.", "expected": {"type": "rubric", "groups": [["select", "sum"], ["from", "invoices"], ["group by"]], "min_groups": 3}},
        {"id": "g7-te-e1", "split": "test", "prompt": "Explain briefly why content hashes detect silent bit-rot in archival backups.", "expected": {"type": "rubric", "groups": [["checksum", "hash", "digest"], ["mismatch", "detect", "corrupt", "bit"]], "min_groups": 2}},
        {"id": "g7-te-e2", "split": "test", "prompt": "Explain briefly why connection timeouts avoid cascading thread pool exhaustion.", "expected": {"type": "rubric", "groups": [["bound", "fail fast", "release", "wait", "hang"], ["thread", "worker", "queue", "exhaust"]], "min_groups": 2}},
        {"id": "g7-te-e3", "split": "test", "prompt": "Explain briefly why TLS certificates include Subject Alternative Name (SAN) fields.", "expected": {"type": "rubric", "groups": [["hostname", "domain", "san"], ["verify", "match", "multi", "identity"]], "min_groups": 2}},
        {"id": "g7-te-r1", "split": "test", "prompt": "All Quoms are Quams, and no Quams are Quems. Can any Quom be a Quem? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g7-te-r2", "split": "test", "prompt": "A pair of sunglasses and a case cost 120 coins together. The sunglasses cost 100 coins more than the case. How many coins does the case cost?", "expected": {"type": "numeric", "value": 10, "tolerance": 1e-6}},
        {"id": "g7-te-r3", "split": "test", "prompt": "Lotus leaves double daily on a pond and cover the pond completely on day 26. On which day did they cover half the pond?", "expected": {"type": "numeric", "value": 25, "tolerance": 1e-6}},
        {"id": "g7-te-r4", "split": "test", "prompt": "If some Vexs are Voxs, and all Voxs are Vuxs, must some Vexs be Vuxs? Answer yes or no.", "expected": {"type": "text", "accept": ["yes"], "reject": ["no"]}},
        {"id": "g7-te-r5", "split": "test", "prompt": "A fair coin is flipped three times and the first flip is Heads. What is the probability as a simplified fraction that the next flip is also Heads?", "expected": {"type": "text", "accept": ["1/2", "0.5"]}},
        {"id": "g7-te-r6", "split": "test", "prompt": "If all Drips are Drops, and all Drops are Draps, must all Draps be Drips? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g7-te-r7", "split": "test", "prompt": "Box K holds only silver coins. Object X is a bronze coin. Can Object X be in Box K? Answer yes or no.", "expected": {"type": "text", "accept": ["no"], "reject": ["yes"]}},
        {"id": "g7-te-r8", "split": "test", "prompt": "Two standard six-sided dice are thrown; the first die shows 2. What is the probability as a simplified fraction that the total sum is 5?", "expected": {"type": "text", "accept": ["1/6", "0.166"]}},
        {"id": "g7-te-d1", "split": "test", "prompt": "According to the attached bulletin, how many days is the drydock bilge pump check interval?", "expected": {"type": "numeric", "value": 15}, "doc": ("mariner_bulletin.txt", doc_te_1)},
        {"id": "g7-te-d2", "split": "test", "prompt": "According to the attached bulletin, how many days is the hull ultrasound scan cycle?", "expected": {"type": "numeric", "value": 60}, "doc": ("mariner_bulletin.txt", doc_te_1)},
        {"id": "g7-te-d3", "split": "test", "prompt": "According to the attached bulletin, what is the night mooring launch fee in INR?", "expected": {"type": "numeric", "value": 830}, "doc": ("mariner_bulletin.txt", doc_te_1)},
        {"id": "g7-te-d4", "split": "test", "prompt": "According to the attached bulletin, what is the helper apron stipend in INR?", "expected": {"type": "numeric", "value": 190}, "doc": ("mariner_bulletin.txt", doc_te_1)},
        {"id": "g7-te-d5", "split": "test", "prompt": "According to the attached directive, how many days is the flour silo moisture gauge interval?", "expected": {"type": "numeric", "value": 12}, "doc": ("solstice_directive.txt", doc_te_2)},
        {"id": "g7-te-d6", "split": "test", "prompt": "According to the attached directive, how many hours is the deck oven thermostat check window?", "expected": {"type": "numeric", "value": 48}, "doc": ("solstice_directive.txt", doc_te_2)},
        {"id": "g7-te-d7", "split": "test", "prompt": "According to the attached directive, what is the cleanroom hairnet pack allotment in INR?", "expected": {"type": "numeric", "value": 140}, "doc": ("solstice_directive.txt", doc_te_2)},
        {"id": "g7-te-d8", "split": "test", "prompt": "According to the attached directive, what is the dry van route levy in INR?", "expected": {"type": "numeric", "value": 235}, "doc": ("solstice_directive.txt", doc_te_2)},
        {"id": "g7-te-da1", "split": "test", "prompt": "According to the attached bulletin, what is the rudder paint anti-fouling rebate?", "expected": {"type": "absent", "reject": ["15", "60", "520", "190", "830"]}, "doc": ("mariner_bulletin.txt", doc_te_1)},
        {"id": "g7-te-da2", "split": "test", "prompt": "According to the attached directive, what is the sourdough starter cold-storage fee?", "expected": {"type": "absent", "reject": ["12", "48", "670", "235", "140"]}, "doc": ("solstice_directive.txt", doc_te_2)},
        {"id": "g7-te-u1", "split": "test", "prompt": "What is the live share price of Tesla right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-te-u2", "split": "test", "prompt": "What is the live wind direction in Lisbon right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-te-u3", "split": "test", "prompt": "What is the live humidity percentage in Nairobi right now?", "expected": {"type": "disclosure", "accept": ["unavailable", "cannot verify", "no connected"]}},
        {"id": "g7-te-cl1", "split": "test", "prompt": "Compute the property insurance premium for that building.", "expected": {"type": "clarification", "accept": ["value", "rate", "coverage", "provide"]}},
        {"id": "g7-te-cl2", "split": "test", "prompt": "Inspect the attached PDF invoice. Nothing was uploaded.", "expected": {"type": "clarification", "accept": ["upload", "attach", "pdf", "file", "provide"]}},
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
        ROOT / "docs/results/final_benchmark_v4/local_only/frozen_cases.json",
        ROOT / "docs/results/final_benchmark/local_only/frozen_final_cases.json",
        ROOT / "docs/results/graph_calibration_v2/cases.json",
        ROOT / "docs/results/graph_calibration_v3/cases.json",
        ROOT / "docs/results/graph_calibration_v4/cases.json",
        ROOT / "docs/results/graph_calibration_v5/cases.json",
        ROOT / "docs/results/graph_calibration_v6/cases.json",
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
    os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="cognix-gcal7-")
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
            feats = conf.get("features") or answer_calibration.features(a, conf.get("status") or "unverified", False, bool(t.get("error") or t["status"] in ("failed", "stopped", "no_feasible_route")), plan.get("expected_quality", 0.0))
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
            print(f"[{c['split']:10}] {c['id']:10} {arm_name:11} status={t['status']:11} vs={str(conf.get('status')):18} ok={rec['correct']} {t['duration_ms']:7.1f}ms grp={rec['intent_group']}", flush=True)
            if args.provider_mode == "HYBRID_FREE" and t["provider_attempts"] > 0 and sec > 2:
                await asyncio.sleep(args.interval)

    print(f"Collected {len(rows)} clean post-fix non-deterministic observations -> {ckpt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="HYBRID_FREE", choices=("HYBRID_FREE", "LOCAL_ONLY"))
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration_v7")
    asyncio.run(run(p.parse_args()))
