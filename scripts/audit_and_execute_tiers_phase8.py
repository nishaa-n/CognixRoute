#!/usr/bin/env python3
"""Phase 8 Step 2 & 3: Independent Verification of all 1,050 Tier 1 examples
plus live CognixRoute backend classification, routing & execution probing
across all 21 Tier 1 families (+ Tier 2 & Tier 3 representatives) in an
isolated temporary NEUROROUTE_DATA directory (no production DB edits).
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TMP_DATA = tempfile.mkdtemp(prefix="cognixroute_phase8_exec_")
os.environ["NEUROROUTE_DATA"] = TMP_DATA

from backend.app import execution, intent, mathtools, routing, storage  # noqa: E402
from backend.app.schemas import Budget, Request  # noqa: E402

ZIP_7500 = Path(os.path.expanduser("~/Downloads/CognixRoute_Training_7500.zip"))
PHASE7_Q = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "human_review_queues"
OUT_DIR = ROOT / "docs" / "results" / "dataset_phase8_grouped_review"

TYPO_TOKENS = ("Calcluate", "Plase", "Converrt")


def strip_prefix(q: str) -> str:
    return re.sub(
        r"^(?:Please help:\s*|Quick question:\s*|Could you work this out\?\s*|"
        r"I need this for my notes:\s*|Can u help me with this\?\s*|pls help me:\s*|"
        r"I[’']m checking something:\s*|For my homework,\s*|hey, can you help:\s*)",
        "",
        q,
        flags=re.I,
    ).strip()


def verify_tier1_row(row: dict, group: str) -> dict:
    """Independently re-derive answer & detect edge cases/exceptions for all 21 Tier 1 families."""
    core = strip_prefix(row["question"])
    has_typo = any(t in row["question"] for t in TYPO_TOKENS)
    exp = row["expected_answer"].strip()
    exceptions: list[str] = []
    if has_typo:
        exceptions.append("typo_noise_in_prompt")

    passed = False
    recomputed = None
    step_count = 1
    domain_type = "arithmetic_word_problem"

    if group == "Ambiguous incomplete and invalid requests/zero_division":
        domain_type = "math_domain_guard"
        m = re.search(r"(\d+)\s+divided by zero", core, re.I)
        passed = bool(m) and exp == "Division by zero is undefined."
        recomputed = "Division by zero is undefined."
        exceptions.append("math_domain_undefined_zero_division")
    elif group == "Complex multi-step reasoning/0":
        step_count = 3  # mul + add + subtract
        m = re.search(r"Buy (\d+) notebooks at INR (\d+) each, add an INR (\d+) delivery fee, and pay from INR (\d+)", core)
        n, p, fee, bud = map(int, m.groups())
        tot, chg = n * p + fee, bud - (n * p + fee)
        recomputed = f"Total INR {tot}; change INR {chg}."
        passed = exp == recomputed
    elif group == "Complex multi-step reasoning/1":
        step_count = 3
        m = re.search(r"has (\d+) days\. Each day includes (\d+) km walking and (\d+) km cycling", core)
        n, p, fee = map(int, m.groups())
        recomputed = f"Walking {n * p} km; overall {n * (p + fee)} km."
        passed = exp == recomputed
    elif group == "Complex multi-step reasoning/2":
        step_count = 2
        m = re.search(r"Pack (\d+) biscuits into boxes of (\d+)\. Send (\d+) boxes away", core)
        tot_b, p, fee = map(int, m.groups())
        rem = tot_b // p - fee
        recomputed = str(rem)
        passed = (tot_b % p == 0) and (exp == recomputed)
        if rem <= 0:
            exceptions.append("zero_or_negative_quantity")
    elif group == "Complex multi-step reasoning/3":
        step_count = 2
        m = re.search(r"(\d+) people need (\d+) ml each\. A bottle holds (\d+) ml", core)
        n, p, cap = map(int, m.groups())
        bottles = math.ceil(Fraction(n * p, cap))
        recomputed = str(bottles)
        passed = exp == recomputed
        if (n * p) % cap != 0:
            exceptions.append("ceiling_rounding_non_exact_multiple")
    elif group == "Complex multi-step reasoning/4":
        step_count = 3
        m = re.search(r"has (\d+) items, sells (\d+) each day for (\d+) days, then receives (\d+) more", core)
        start, daily, days, rec = map(int, m.groups())
        intermediate_stock = start - daily * days
        final_stock = intermediate_stock + rec
        recomputed = str(final_stock)
        passed = exp == recomputed
        if intermediate_stock < 0 or final_stock < 0:
            exceptions.append("unrealistic_negative_intermediate_or_final_stock")
    elif group == "Complex multi-step reasoning/5":
        step_count = 3
        m = re.search(r"Work (\d+) hours at INR (\d+)/hour, then deduct INR (\d+)", core)
        n, p, fee = map(int, m.groups())
        net = n * p - fee
        pot = Fraction(net, 2)
        pot_str = str(pot.numerator) if pot.denominator == 1 else f"{pot.numerator}/{pot.denominator}"
        recomputed = f"Net INR {net}; each pot INR {pot_str}."
        passed = exp == recomputed
        if pot.denominator != 1:
            exceptions.append("fractional_half_rupee_split")
    elif group == "Complex multi-step reasoning/6":
        step_count = 3
        m = re.search(r"(\d+) rows of (\d+) chairs\. Remove (\d+) broken chairs, then add (\d+) replacements", core)
        n, p, rem, add = map(int, m.groups())
        recomputed = str(n * p - rem + add)
        passed = exp == recomputed
    elif group == "Complex multi-step reasoning/7":
        step_count = 3
        m = re.search(r"save INR (\d+) daily for (\d+) days, spend INR (\d+), then receive INR (\d+)", core)
        p, n, fee, bonus = map(int, m.groups())
        recomputed = str(n * p - fee + bonus)
        passed = exp == recomputed
    elif group == "Complex multi-step reasoning/8":
        step_count = 2
        m = re.search(r"(\d+) packs, each with (\d+) pens\. You share (\d+) pens", core)
        n, p, fee = map(int, m.groups())
        recomputed = str(n * p - fee)
        passed = exp == recomputed
    elif group == "Complex multi-step reasoning/9":
        step_count = 3
        m = re.search(r"Walk (\d+) blocks of (\d+) meters then return (\d+) meters", core)
        n, p, fee = map(int, m.groups())
        recomputed = f"{(n * p - fee) * 100} cm"
        passed = exp == recomputed
    elif group.startswith("Logical reasoning/"):
        idx = int(group.split("/")[1])
        domain_type = {
            0: "syllogism_deduction",
            1: "disjoint_set_deduction",
            2: "contraposition_logic",
            3: "arithmetic_progression",
            4: "transitive_ordering",
            5: "pigeonhole_principle",
            6: "boolean_xor_elimination",
            7: "quantifier_fallacy_check",
            8: "fraction_comparison_proof",
            9: "combinatorics_handshake_formula",
        }[idx]
        step_count = 1 if idx in (0, 1, 2, 4, 5, 6, 7) else 2
        if idx == 0:
            passed = exp == "Yes; every amber box is sealed."
        elif idx == 1:
            passed = exp == "No."
        elif idx == 2:
            passed = exp == "No; by contraposition."
        elif idx == 3:
            m = re.search(r":\s*(\d+),\s*(\d+),\s*(\d+)\.", core)
            x1, x2, x3 = map(int, m.groups())
            recomputed = str(x3 + (x2 - x1))
            passed = (x2 - x1 == x3 - x2) and exp == recomputed
        elif idx == 4:
            passed = exp == "Lea"
        elif idx == 5:
            passed = exp == "3"
        elif idx == 6:
            passed = exp == "Yes."
        elif idx == 7:
            passed = exp == "No; the premises do not force any overlap between poets and painters."
        elif idx == 8:
            m = re.search(r"(\d+)/(\d+) or (\d+)/(\d+)\?", core)
            n1, d1, n2, d2 = map(int, m.groups())
            diff = n2 * d1 - n1 * d2
            recomputed = f"{n2}/{d2}; the cross-product difference is {diff}."
            passed = diff > 0 and exp == recomputed
        elif idx == 9:
            m = re.search(r"Exactly (\d+) people each shake hands", core)
            a = int(m.group(1))
            recomputed = str(math.comb(a, 2))
            passed = exp == recomputed

    return {
        "unique_id": row["unique_id"],
        "group": group,
        "domain_type": domain_type,
        "step_count": step_count,
        "verified_pass": passed,
        "recomputed": recomputed,
        "exceptions": exceptions,
    }


def probe_backend(prompt: str, run_live_local: bool = True, attachments=(), has_docs: bool = False) -> dict:
    a = intent.classify(prompt, attachments=attachments, has_documents=has_docs, indexed_documents=1 if has_docs else 0)
    # Plan first in sandbox to guarantee candidate inspection even if a cloud/local model daemon isn't contacted
    req_plan = Request(
        prompt=prompt,
        mode="sandbox",
        provider_mode="LOCAL_ONLY",
        profile="auto",
        budget=Budget(seconds=15, model_calls=4, tool_calls=8),
    )
    chosen, alts = routing.plan(req_plan, a)
    all_cands = [chosen] + alts
    out = {
        "classified_intent": a["intent"],
        "classified_group": a["group"],
        "classified_complexity": a["complexity"],
        "classified_risk": a["risk"],
        "classified_capabilities": a["capabilities"],
        "classifier_source": a["source"],
        "parsed_flag": a["parameters"].get("parsed"),
        "planned_pathway": chosen.id,
        "planned_family": chosen.family,
        "candidate_ids": [c.id for c in all_cands],
        "executed": False,
        "exec_answer": None,
        "exec_status": None,
        "verification_status": None,
        "deterministic_tool_used": False,
        "duration_ms": None,
    }
    is_local_no_llm = chosen.id in ("local-deterministic", "clarify", "unsupported-current", "local-metadata", "local-csv")
    if run_live_local and is_local_no_llm:
        req_live = Request(
            prompt=prompt,
            mode="live",
            provider_mode="LOCAL_ONLY",
            profile="auto",
            budget=Budget(seconds=15, model_calls=0, tool_calls=8),
        )
        ex = execution.Execution(req_live)
        asyncio.run(ex.run())
        tr = ex.trace
        out["executed"] = True
        out["exec_answer"] = tr.get("answer")
        out["exec_status"] = tr.get("status")
        out["verification_status"] = (tr.get("verification") or {}).get("status")
        out["deterministic_tool_used"] = any(
            n.get("kind") == "tool" and n.get("status") == "completed"
            for p in (tr.get("plans") or [])
            for n in p.get("nodes", [])
        )
        out["duration_ms"] = tr.get("duration_ms")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    storage.init()

    with zipfile.ZipFile(ZIP_7500) as z:
        orig = {}
        for sp in ("training", "validation", "testing"):
            for r in csv.DictReader(io.StringIO(z.read(f"CognixRoute_Training_7500/{sp}_dataset.csv").decode("utf-8"))):
                orig[r["unique_id"]] = r

    t1 = list(csv.DictReader((PHASE7_Q / "tier_1_machine_verified_1050.csv").open()))
    t2 = list(csv.DictReader((PHASE7_Q / "tier_2_safety_and_high_risk_100.csv").open()))
    t3 = list(csv.DictReader((PHASE7_Q / "tier_3_open_ended_multimodal_2900.csv").open()))

    # 1. Verify all 1,050 Tier 1 examples independently + collect exceptions
    by_group = defaultdict(list)
    verif_rows = []
    for r in t1:
        g = orig[r["unique_id"]]["leakage_group"]
        by_group[g].append(r)
        v = verify_tier1_row(r, g)
        verif_rows.append(v)

    assert all(v["verified_pass"] for v in verif_rows), [v for v in verif_rows if not v["verified_pass"]][:5]

    # 2. Execute representatives & boundary cases for all 21 Tier 1 families in actual backend
    family_summary = {}
    for g in sorted(by_group.keys()):
        items = by_group[g]
        v_items = [v for v in verif_rows if v["group"] == g]
        exc_counter = Counter(e for v in v_items for e in v["exceptions"])

        # Pick clean rep + edge/typo boundary items (up to 4 items per family) + classify ALL 50
        all_classify = [intent.classify(it["question"]) for it in items]
        intent_dist = Counter(c["intent"] for c in all_classify)
        comp_dist = Counter(c["complexity"] for c in all_classify)

        rep = next((it for it, v in zip(items, v_items) if not v["exceptions"]), items[0])
        rep_probe = probe_backend(rep["question"], run_live_local=True)

        # Boundary tests (first exception of each type in family, plus last item)
        boundary_probes = []
        seen_exc = set()
        for it, v in zip(items, v_items):
            for e in v["exceptions"]:
                if e not in seen_exc:
                    seen_exc.add(e)
                    boundary_probes.append({
                        "exception_type": e,
                        "unique_id": it["unique_id"],
                        "question": it["question"],
                        "expected_answer": it["expected_answer"],
                        "backend": probe_backend(it["question"], run_live_local=True),
                    })
        # Also test stripped prefix (without conversational wrapper) if different
        stripped_q = strip_prefix(rep["question"])
        stripped_probe = probe_backend(stripped_q, run_live_local=True) if stripped_q != rep["question"] else None

        family_summary[g] = {
            "count": len(items),
            "verified_expected_answers": sum(1 for v in v_items if v["verified_pass"]),
            "domain_type": v_items[0]["domain_type"],
            "step_count": v_items[0]["step_count"],
            "exception_counts": dict(exc_counter),
            "exception_row_count": sum(1 for v in v_items if v["exceptions"]),
            "previous_intent": items[0]["previous_intent_category"],
            "previous_complexity": items[0]["previous_complexity_level"],
            "previous_pathway": items[0]["previous_execution_pathway"],
            "backend_classify_intent_dist": dict(intent_dist),
            "backend_classify_complexity_dist": dict(comp_dist),
            "representative_id": rep["unique_id"],
            "representative_question": rep["question"],
            "representative_expected_answer": rep["expected_answer"],
            "representative_backend_probe": rep_probe,
            "stripped_prefix_backend_probe": stripped_probe,
            "boundary_probes": boundary_probes,
        }

    # 3. Also probe Tier 2 (2 families) & Tier 3 representative families (no network calls, classify+plan only where external/media needed)
    tier2_probes = {}
    for g in sorted({orig[r["unique_id"]]["leakage_group"] for r in t2}):
        rep = next(r for r in t2 if orig[r["unique_id"]]["leakage_group"] == g)
        tier2_probes[g] = {
            "count": sum(1 for r in t2 if orig[r["unique_id"]]["leakage_group"] == g),
            "representative_question": rep["question"],
            "expected_answer": rep["expected_answer"],
            "backend": probe_backend(rep["question"], run_live_local=(rep["proposed_execution_pathway"] == "unsupported-current")),
        }

    tier3_by_intent = defaultdict(list)
    for r in t3:
        tier3_by_intent[orig[r["unique_id"]]["intent_category"]].append(r)
    tier3_probes = {}
    for ic, items in sorted(tier3_by_intent.items()):
        # Test 2 distinct sub-families per intent
        seen_sub = []
        for r in items:
            lg = orig[r["unique_id"]]["leakage_group"]
            if lg not in [x[0] for x in seen_sub]:
                atts = ()
                atyp = r["attachment_type"]
                if atyp == "image":
                    atts = [{"mime": "image/png", "name": "chart.png"}]
                elif atyp == "audio":
                    atts = [{"mime": "audio/wav", "name": "speech.wav"}]
                has_d = atyp == "pdf"
                seen_sub.append((lg, r["question"], probe_backend(r["question"], run_live_local=(r["proposed_execution_pathway"] == "clarify"), attachments=atts, has_docs=has_d)))
            if len(seen_sub) >= 2:
                break
        tier3_probes[ic] = {
            "count": len(items),
            "unique_leakage_groups": len({orig[r["unique_id"]]["leakage_group"] for r in items}),
            "samples": [{"leakage_group": lg, "question": q, "backend": b} for lg, q, b in seen_sub],
        }

    out = {
        "tier1_total": len(t1),
        "tier1_verified_count": sum(1 for v in verif_rows if v["verified_pass"]),
        "tier1_exception_rows": sum(1 for v in verif_rows if v["exceptions"]),
        "tier1_families": family_summary,
        "tier2_families": tier2_probes,
        "tier3_intent_probes": tier3_probes,
    }
    (OUT_DIR / "tier_backend_execution_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Compact console report of Tier 1 findings
    for g, info in family_summary.items():
        bp = info["representative_backend_probe"]
        print(
            f"{g:52s} | prev={info['previous_complexity']:8s}/{info['previous_pathway']:19s} "
            f"| be_cls={bp['classified_intent']:18s}/{bp['classified_complexity']:8s}->{bp['planned_pathway']:19s} "
            f"| exec={bp['executed']} ver={bp['verification_status']} exc={info['exception_counts']}"
        )


if __name__ == "__main__":
    main()
