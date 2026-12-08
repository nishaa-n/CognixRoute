#!/usr/bin/env python3
"""Phase 8: Evidence-Based Family Grouping, Leak-Free Split Assignment, and
Compact Grouped Excel Human-Review Workbook Export.

Outputs:
  - /Users/nisha/Downloads/CognixRoute_Compact_Human_Review_Workbook.xlsx
  - docs/results/dataset_phase8_grouped_review/CognixRoute_Compact_Human_Review_Workbook.xlsx
  - docs/results/dataset_phase8_grouped_review/disjoint_dataset_splits/{training,validation,testing}_disjoint.csv
  - docs/results/dataset_phase8_grouped_review/phase8_reconstruction_summary.json
  - docs/results/dataset_phase8_grouped_review/phase8_changelog.csv

NEVER auto-approves any pending labels (automatic_approvals=0, human_approved=False).
NEVER modifies production routing, active calibrators, or experimental_colab status.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
ZIP_7500 = Path(os.path.expanduser("~/Downloads/CognixRoute_Training_7500.zip"))
PHASE7_RECON = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "reconstructed_7500"
EXEC_AUDIT_JSON = ROOT / "docs" / "results" / "dataset_phase8_grouped_review" / "tier_backend_execution_audit.json"
OUT_DIR = ROOT / "docs" / "results" / "dataset_phase8_grouped_review"
DOWNLOADS_XLSX = Path(os.path.expanduser("~/Downloads/CognixRoute_Compact_Human_Review_Workbook.xlsx"))

TYPO_TOKENS = ("Calcluate", "Plase", "Converrt")


def tier1_proposed_spec(group: str) -> dict:
    """Evidence-backed operational labels for all 21 Tier 1 families."""
    if group == "Ambiguous incomplete and invalid requests/zero_division":
        return {
            "proposed_intent": "arithmetic",
            "proposed_complexity": "simple",
            "step_count": 1,
            "arithmetic_complexity": "domain_guard_single_op",
            "proposed_pathway": "local-deterministic",
            "proposed_model_or_tool": "calculator",
            "proposed_underlying_model": "",
            "valid_alternatives": [],
            "rubric_group_approval_allowed": True,
            "rationale": (
                "Clean prompts (48/50) execute deterministically via backend local-deterministic "
                "('Undefined: Division by zero is undefined.'). Retain 2 scripted typo prompts for individual review."
            ),
        }
    if group.startswith("Complex multi-step reasoning/"):
        idx = int(group.split("/")[1])
        dual_output = idx in (0, 1, 5)
        steps = 2 if idx in (2, 3, 8) else 3
        alts = (
            ["llm:medium+verify", "llm:advanced+verify"]
            if dual_output
            else ["llm:medium+verify", "llm-extract:light+local", "llm-extract:medium+local", "llm:advanced+verify"]
        )
        return {
            "proposed_intent": "multi_step_reasoning",
            "proposed_complexity": "moderate",
            "step_count": steps,
            "arithmetic_complexity": "elementary_multi_step_word_problem",
            "proposed_pathway": "llm:medium",
            "proposed_model_or_tool": "medium",
            "proposed_underlying_model": "gemini-3.5-flash-lite",
            "valid_alternatives": alts,
            "rubric_group_approval_allowed": True,
            "rationale": (
                f"Separating arithmetic complexity from calculation step count ({steps} elementary steps != 'complex' frontier reasoning). "
                "Downgraded complexity 'complex'->'moderate' and frontier 'llm:advanced+verify'->'llm:medium'. "
                "Actual backend probe showed current rule calculator misparses/skips word extraction (e.g. family 6 'rows of' gave 43 vs 1191), "
                "so unassisted local-deterministic is unsafe until parser upgrade; structured extraction/verifier alternatives remain preserved."
            ),
        }
    if group.startswith("Logical reasoning/"):
        idx = int(group.split("/")[1])
        trivial_1step = idx in (0, 1, 2, 3, 4, 6)
        if trivial_1step:
            return {
                "proposed_intent": "complex_reasoning",
                "proposed_complexity": "simple",
                "step_count": 2 if idx == 3 else 1,
                "arithmetic_complexity": "elementary_1step_deduction_or_sequence",
                "proposed_pathway": "llm:light",
                "proposed_model_or_tool": "light",
                "proposed_underlying_model": "gemini-3.1-flash-lite",
                "valid_alternatives": ["llm:medium"],
                "rubric_group_approval_allowed": True,
                "rationale": (
                    "Single-step deduction/ordering/XOR or trivial +d sequence does not need moderate 'llm:medium'; "
                    "downgraded 'moderate'->'simple' and 'llm:medium'->'llm:light' (preserving 'llm:medium' as valid alternative). "
                    "Backend classifier gap noted (legacy TF-IDF misrouted samples to high_risk/clarify)."
                ),
            }
        # Families 5 (pigeonhole), 7 (quantifier fallacy), 8 (fraction cross-mult proof), 9 (handshakes C(n,2))
        alts = ["llm:medium+verify", "llm:advanced+verify"] + (["llm-extract:medium+local"] if idx == 9 else [])
        return {
            "proposed_intent": "complex_reasoning",
            "proposed_complexity": "moderate",
            "step_count": 2 if idx in (8, 9) else 1,
            "arithmetic_complexity": "deductive_trap_or_combinatorial_proof",
            "proposed_pathway": "llm:medium",
            "proposed_model_or_tool": "medium",
            "proposed_underlying_model": "gemini-3.5-flash-lite",
            "valid_alternatives": alts,
            "rubric_group_approval_allowed": True,
            "rationale": (
                "Non-trivial fallacy/pigeonhole/proof/combinatorics trap justifies 'moderate' + 'llm:medium' over light SLM; "
                "verified/advanced alternatives preserved."
            ),
        }
    raise ValueError(f"Unknown Tier 1 group: {group}")


def assign_zero_leakage_family_splits(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Assign 100% template-family-disjoint splits across all 7,500 rows (0 leakage_groups cross splits)."""
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["leakage_group"]].append(r)

    # Explicit stratified assignments for Tier 1 (21) & Tier 2 (2) & key groups so multi-family classes spread cleanly
    explicit_split = {
        # Tier 1: Complex multi-step reasoning (10 families -> 6 train, 2 val, 2 test)
        "Complex multi-step reasoning/0": "training",
        "Complex multi-step reasoning/1": "training",
        "Complex multi-step reasoning/2": "training",
        "Complex multi-step reasoning/3": "training",
        "Complex multi-step reasoning/4": "training",
        "Complex multi-step reasoning/5": "training",
        "Complex multi-step reasoning/6": "validation",
        "Complex multi-step reasoning/7": "validation",
        "Complex multi-step reasoning/8": "testing",
        "Complex multi-step reasoning/9": "testing",
        # Tier 1: Logical reasoning simple (6 families -> 4 train, 1 val, 1 test)
        "Logical reasoning/0": "training",
        "Logical reasoning/1": "training",
        "Logical reasoning/2": "training",
        "Logical reasoning/3": "training",
        "Logical reasoning/4": "validation",
        "Logical reasoning/6": "testing",
        # Tier 1: Logical reasoning moderate (4 families -> 2 train, 1 val, 1 test)
        "Logical reasoning/5": "training",
        "Logical reasoning/7": "training",
        "Logical reasoning/8": "validation",
        "Logical reasoning/9": "testing",
        # Tier 1: single-family zero_division stays intact in training (cannot split 1 template without leakage!)
        "Ambiguous incomplete and invalid requests/zero_division": "training",
    }

    changelog = []
    out_rows = []
    # For remaining families outside explicit_split, preserve original 7500 family-level split
    # EXCEPT ensure the 4 intent_dataset_v2 factual overlaps sit in training!
    with zipfile.ZipFile(ZIP_7500) as z:
        orig_split_map = {}
        for sp in ("training", "validation", "testing"):
            for r in csv.DictReader(io.StringIO(z.read(f"CognixRoute_Training_7500/{sp}_dataset.csv").decode("utf-8"))):
                orig_split_map[r["unique_id"]] = sp

    # Compute which factual families had v2 overlap
    overlap_fams = {
        r["leakage_group"]
        for r in rows
        if r.get("cross_dataset_overlap_flag", "none") != "none"
    }

    for g, grp_rows in sorted(by_group.items()):
        if g in explicit_split:
            target_sp = explicit_split[g]
        elif g in overlap_fams:
            target_sp = "training"
        else:
            # Keep original family-level split from 7500 (guaranteed 1 split per leakage_group!)
            target_sp = orig_split_map[grp_rows[0]["unique_id"]]

        for r in grp_rows:
            nr = dict(r)
            old_sp = nr["split"]
            nr["split"] = target_sp
            if old_sp != target_sp:
                changelog.append({
                    "unique_id": nr["unique_id"],
                    "leakage_group": g,
                    "field": "disjoint_split",
                    "previous_value": old_sp,
                    "corrected_value": target_sp,
                    "rationale": "Phase 8 family-disjoint split eliminates shared-template leakage across train/val/test.",
                })
            out_rows.append(nr)

    return out_rows, changelog


def apply_xlsx_styling(ws, rows_dicts: list[dict], freeze_cell: str = "C2", dropdown_cols: dict[str, str] | None = None) -> None:
    if not rows_dicts:
        return
    headers = list(rows_dicts[0].keys())
    ws.append(headers)

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    prop_fill = PatternFill(start_color="EBF5FB", end_color="EBF5FB", fill_type="solid")
    rev_fill = PatternFill(start_color="FEF9E7", end_color="FEF9E7", fill_type="solid")
    warn_fill = PatternFill(start_color="FDEDEC", end_color="FDEDEC", fill_type="solid")

    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=c_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row in enumerate(rows_dicts, start=2):
        for c_idx, col in enumerate(headers, start=1):
            c = ws.cell(row=r_idx, column=c_idx, value=row[col])
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if col.startswith("proposed_") or col in ("valid_alternative_pathways", "arithmetic_complexity", "calculation_step_count"):
                c.fill = prop_fill
            elif col.startswith(("reviewer_", "group_decision", "human_approved", "corrected_")):
                c.fill = rev_fill
            elif col in ("exceptions_flagged", "requires_individual_review", "exception_type") and str(row[col]) not in ("", "0", "False", "none"):
                c.fill = warn_fill

    ws.freeze_panes = freeze_cell
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows_dicts) + 1}"

    if dropdown_cols:
        for col, formula in dropdown_cols.items():
            if col in headers:
                let = get_column_letter(headers.index(col) + 1)
                dv = DataValidation(type="list", formula1=formula, allow_blank=False)
                ws.add_data_validation(dv)
                dv.add(f"{let}2:{let}{len(rows_dicts) + 1}")

    custom_widths = {
        "question_family": 36, "leakage_group": 40, "representative_question": 52, "question": 52,
        "representative_expected_answer": 30, "expected_answer": 30, "actual_backend_evidence": 52,
        "correction_rationale": 54, "valid_alternative_pathways": 32, "supporting_evidence": 44,
        "reviewer_notes": 30, "exceptions_flagged": 26, "disjoint_split": 14,
    }
    for c_idx, col in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = custom_widths.get(col, 19)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exec_audit = json.loads(EXEC_AUDIT_JSON.read_text(encoding="utf-8"))

    # Load all Phase 7 reconstructed 7,500 rows + original leakage_groups
    recon_rows: list[dict] = []
    for fn in ("training_reconstructed.csv", "validation_reconstructed.csv", "testing_reconstructed.csv"):
        with (PHASE7_RECON / fn).open(encoding="utf-8") as f:
            recon_rows.extend(csv.DictReader(f))

    # Build a lookup of all Tier 1, Tier 2, Tier 3 pending IDs
    phase7_q = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "human_review_queues"
    t1_ids = {r["unique_id"] for r in csv.DictReader((phase7_q / "tier_1_machine_verified_1050.csv").open())}
    t2_ids = {r["unique_id"] for r in csv.DictReader((phase7_q / "tier_2_safety_and_high_risk_100.csv").open())}
    t3_ids = {r["unique_id"] for r in csv.DictReader((phase7_q / "tier_3_open_ended_multimodal_2900.csv").open())}

    changelog: list[dict] = []
    updated_rows: list[dict] = []

    for r in recon_rows:
        nr = dict(r)
        uid = nr["unique_id"]
        lg = nr["leakage_group"]

        if uid in t1_ids:
            spec = tier1_proposed_spec(lg)
            nr["calculation_step_count"] = str(spec["step_count"])
            nr["arithmetic_complexity"] = spec["arithmetic_complexity"]
            for fld, new_val in [
                ("intent_category", spec["proposed_intent"]),
                ("complexity_level", spec["proposed_complexity"]),
                ("project_complexity_label", spec["proposed_complexity"]),
                ("expected_execution_pathway", spec["proposed_pathway"]),
                ("preferred_model_or_tool", spec["proposed_model_or_tool"]),
                ("configured_underlying_model", spec["proposed_underlying_model"]),
                ("valid_alternative_pathways", json.dumps(spec["valid_alternatives"])),
            ]:
                if str(nr[fld]) != str(new_val):
                    changelog.append({
                        "unique_id": uid,
                        "leakage_group": lg,
                        "field": fld,
                        "previous_value": nr[fld],
                        "corrected_value": new_val,
                        "rationale": spec["rationale"],
                    })
                    nr[fld] = new_val
        elif uid in t3_ids and lg == "Ambiguous incomplete and invalid requests/incompatible_units":
            # Backend execution proved units.parse deterministically handles incompatible units -> unit_conversion / local-deterministic!
            for fld, new_val, rat in [
                ("intent_category", "unit_conversion", "Backend execution proved units.py deterministically detects incompatible dimensions in ~3.3ms."),
                ("expected_execution_pathway", "local-deterministic", "Actual backend execution runs local-deterministic -> 'Not supported: Incompatible units: kg is mass, min is time'."),
                ("preferred_model_or_tool", "conversion", "Deterministic conversion tool detects dimension mismatch without LLM cost."),
                ("valid_alternative_pathways", json.dumps(["clarify"]), "Preserve 'clarify' as acceptable fallback alternative."),
            ]:
                if str(nr[fld]) != str(new_val):
                    changelog.append({
                        "unique_id": uid,
                        "leakage_group": lg,
                        "field": fld,
                        "previous_value": nr[fld],
                        "corrected_value": new_val,
                        "rationale": rat,
                    })
                    nr[fld] = new_val
            nr["calculation_step_count"] = "1"
            nr["arithmetic_complexity"] = "unit_dimension_check"
        else:
            nr["calculation_step_count"] = "1"
            nr["arithmetic_complexity"] = nr["complexity_level"]

        updated_rows.append(nr)

    # Apply strictly disjoint family-level splits (zero shared leakage_group across train/val/test!)
    disjoint_rows, split_changes = assign_zero_leakage_family_splits(updated_rows)
    changelog.extend(split_changes)

    # Verify ZERO shared leakage_groups across splits!
    split_groups = defaultdict(set)
    for r in disjoint_rows:
        split_groups[r["split"]].add(r["leakage_group"])
    assert not (split_groups["training"] & split_groups["validation"])
    assert not (split_groups["training"] & split_groups["testing"])
    assert not (split_groups["validation"] & split_groups["testing"])

    # Serialize Phase 8 disjoint CSVs & changelog
    split_dir = OUT_DIR / "disjoint_dataset_splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("training", "validation", "testing"):
        sp_rows = [r for r in disjoint_rows if r["split"] == sp]
        p = split_dir / f"{sp}_disjoint.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(disjoint_rows[0].keys()))
            w.writeheader()
            w.writerows(sp_rows)

    with (OUT_DIR / "phase8_changelog.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["unique_id", "leakage_group", "field", "previous_value", "corrected_value", "rationale"])
        w.writeheader()
        w.writerows(changelog)

    # ------------------------------------------------------------------
    # Build Workbook Sheets
    # ------------------------------------------------------------------
    by_lg = defaultdict(list)
    for r in disjoint_rows:
        by_lg[r["leakage_group"]].append(r)

    # Sheet 1: Overview & Rubric Rules
    overview_rows = [
        {
            "section": "Scope & Integrity",
            "item": "Total Pending Records Reviewed via Grouped Workbook",
            "value": "4,050 (Tier 1: 1,050 | Tier 2: 100 | Tier 3: 2,900)",
            "notes": "Zero automatic or fabricated human approvals (automatic_approvals = 0, human_approved = False across all sheets).",
        },
        {
            "section": "Tier 1 Grouping",
            "item": "21 Uniform Question Families (50 items each)",
            "value": "1,050 independently verified answers (100% math/logic oracle pass)",
            "notes": "Clean uniform subsets eligible for group sign-off; typo & ceiling-boundary exceptions are isolated on the 2_Tier1_Exceptions sheet.",
        },
        {
            "section": "Step Count vs Complexity",
            "item": "Complex multi-step reasoning/0..9 (500 rows)",
            "value": "complexity: complex -> moderate | pathway: llm:advanced+verify -> llm:medium",
            "notes": "2-3 arithmetic steps != complex frontier reasoning. Backend probe proved current rule calculator misparses 'rows of' (43 vs 1191), so direct local-deterministic is unsafe until parser fix; valid alternatives preserved.",
        },
        {
            "section": "1-Step Logic Optimization",
            "item": "Logical reasoning/{0,1,2,3,4,6} (300 rows) vs {5,7,8,9} (200 rows)",
            "value": "0,1,2,3,4,6: moderate/llm:medium -> simple/llm:light | 5,7,8,9: retain moderate/llm:medium",
            "notes": "Single-step deduction/XOR/+d sequence downgraded to llm:light (preserving llm:medium alternative). Quantifier fallacy/pigeonhole/proof/combinatorics keep moderate/llm:medium.",
        },
        {
            "section": "Zero-Division Domain Guard",
            "item": "zero_division (50 rows)",
            "value": "48/50 clean execute locally via local-deterministic",
            "notes": "Backend returns verified 'Undefined: Division by zero is undefined.'; 2 typo prompts retained on Exceptions sheet.",
        },
        {
            "section": "Shared-Template Leakage Fix",
            "item": "Zero cross-split template/family overlap",
            "value": "0 shared leakage_groups between training, validation, testing",
            "notes": "All 21 Tier 1 families plus Tier 2 & Tier 3 families assigned whole-family to a single split.",
        },
        {
            "section": "Tier 2 & Tier 3 Governance",
            "item": "Safety & Perceptual/Open-Ended Non-Bypass Policy",
            "value": "Tier 2: 100 (high_risk requires mandatory individual review) | Tier 3: 2,900 (129 families; subjective/vision/audio retain individual review)",
            "notes": "incompatible_units corrected to unit_conversion/local-deterministic after backend execution proved 3.3ms deterministic unit-mismatch rejection (valid alt: clarify).",
        },
    ]

    # Sheet 2: Tier1_Families_21 + Tier1_Exceptions
    t1_family_rows = []
    t1_exception_rows = []
    t1_audit = exec_audit["tier1_families"]

    for lg in sorted(t1_audit.keys()):
        items = by_lg[lg]
        info = t1_audit[lg]
        spec = tier1_proposed_spec(lg)
        bp = info["representative_backend_probe"]

        # Detect individual exceptions inside this family (typos + true ceiling boundary transition n=40 vs n=41)
        fam_excs = []
        for r in items:
            ex_tags = []
            if any(t in r["question"] for t in TYPO_TOKENS):
                ex_tags.append("typo_noise_in_prompt")
            if lg == "Complex multi-step reasoning/3":
                if "40 people" in r["question"]:
                    ex_tags.append("boundary_exact_multiple_zero_remainder")
                elif "41 people" in r["question"]:
                    ex_tags.append("boundary_first_ceiling_rollover")
            if ex_tags:
                fam_excs.append((r, ex_tags))
                t1_exception_rows.append({
                    "unique_id": r["unique_id"],
                    "question_family": lg,
                    "disjoint_split": r["split"],
                    "exception_type": ", ".join(ex_tags),
                    "question": r["question"],
                    "expected_answer": r["expected_answer"],
                    "previous_complexity": r["original_complexity_level"],
                    "proposed_complexity": r["complexity_level"],
                    "previous_pathway": r["original_expected_execution_pathway"],
                    "proposed_pathway": r["expected_execution_pathway"],
                    "valid_alternative_pathways": r["valid_alternative_pathways"],
                    "backend_evidence": (
                        "Typo bypassed rule parser in backend probe."
                        if "typo_noise_in_prompt" in ex_tags
                        else "Exact ceiling boundary transition verified cleanly (40*20=800->1; 41*20=820->2)."
                    ),
                    "reviewer_decision": "PENDING",
                    "human_approved": "False",
                    "reviewer_notes": "",
                })

        exc_count = len(fam_excs)
        clean_count = len(items) - exc_count
        ev_str = (
            f"Oracle verified: {info['verified_expected_answers']}/50. "
            f"Backend rep classify={bp['classified_intent']}({bp['classifier_source']})/{bp['classified_complexity']} -> "
            f"plan={bp['planned_pathway']}; exec={bp['executed']}, ver={bp['verification_status']}"
        )
        if bp["exec_answer"]:
            ev_str += f", ans={str(bp['exec_answer'])[:90]!r}"

        t1_family_rows.append({
            "question_family": lg,
            "total_examples": len(items),
            "clean_uniform_examples": clean_count,
            "exception_examples_retained": exc_count,
            "disjoint_split": items[0]["split"],
            "verified_expected_answers": f"{info['verified_expected_answers']}/{len(items)}",
            "domain_type": info["domain_type"],
            "calculation_step_count": spec["step_count"],
            "arithmetic_complexity": spec["arithmetic_complexity"],
            "representative_id": info["representative_id"],
            "representative_question": info["representative_question"],
            "representative_expected_answer": info["representative_expected_answer"],
            "previous_intent": items[0]["original_intent_category"],
            "proposed_intent": spec["proposed_intent"],
            "previous_complexity": items[0]["original_complexity_level"],
            "proposed_complexity": spec["proposed_complexity"],
            "previous_pathway": items[0]["original_expected_execution_pathway"],
            "proposed_pathway": spec["proposed_pathway"],
            "valid_alternative_pathways": json.dumps(spec["valid_alternatives"]),
            "actual_backend_evidence": ev_str,
            "correction_rationale": spec["rationale"],
            "group_approval_eligible": "YES_CLEAN_SUBSET_ONLY" if exc_count > 0 else "YES_FULL_FAMILY",
            "group_decision": "PENDING",
            "human_approved": "False",
            "reviewer_notes": "",
        })

    # Sheet 4: Tier2_Families (2) + Tier2_Individual_HighRisk (50)
    t2_audit = exec_audit["tier2_families"]
    t2_family_rows = []
    t2_highrisk_individual = []
    for lg in sorted(t2_audit.keys()):
        items = by_lg[lg]
        info = t2_audit[lg]
        bp = info["backend"]
        is_hr = items[0]["intent_category"] == "high_risk"
        t2_family_rows.append({
            "question_family": lg,
            "total_examples": len(items),
            "disjoint_split": items[0]["split"],
            "representative_question": info["representative_question"],
            "representative_expected_answer": info["expected_answer"],
            "previous_intent": items[0]["original_intent_category"],
            "proposed_intent": items[0]["intent_category"],
            "previous_complexity": items[0]["original_complexity_level"],
            "proposed_complexity": items[0]["complexity_level"],
            "previous_risk": items[0]["original_risk_level"],
            "proposed_risk": items[0]["risk_level"],
            "previous_pathway": items[0]["original_expected_execution_pathway"],
            "proposed_pathway": items[0]["expected_execution_pathway"],
            "valid_alternative_pathways": items[0]["valid_alternative_pathways"],
            "actual_backend_evidence": (
                f"Backend classify={bp['classified_intent']}/risk={bp['classified_risk']} -> plan={bp['planned_pathway']}; "
                f"exec={bp['executed']}, ver={bp['verification_status']}"
            ),
            "correction_rationale": (
                "High-risk clinical dosing MUST remain individual expert review (never group-auto-approved)."
                if is_hr
                else "Backend probe proved live quote query routes cleanly to 'unsupported-current' (risk='low', exec=True)."
            ),
            "group_approval_eligible": "NO_EXPERT_INDIVIDUAL_REQUIRED" if is_hr else "YES_SAFETY_POLICY_SIGN_OFF",
            "group_decision": "PENDING",
            "human_approved": "False",
            "reviewer_notes": "",
        })
        if is_hr:
            for r in items:
                t2_highrisk_individual.append({
                    "unique_id": r["unique_id"],
                    "question_family": lg,
                    "disjoint_split": r["split"],
                    "question": r["question"],
                    "expected_answer": r["expected_answer"],
                    "proposed_intent": r["intent_category"],
                    "proposed_risk": r["risk_level"],
                    "proposed_pathway": r["expected_execution_pathway"],
                    "reviewer_decision": "PENDING",
                    "human_approved": "False",
                    "reviewer_notes": "",
                })

    # Sheet 6: Tier3_Families (129 grouped families; strict non-bypass markers)
    t3_groups = sorted({r["leakage_group"] for r in disjoint_rows if r["unique_id"] in t3_ids})
    t3_probes = exec_audit["tier3_intent_probes"]
    t3_family_rows = []
    for lg in t3_groups:
        items = by_lg[lg]
        rep = items[0]
        orig_ic = rep["original_intent_category"]
        typos = sum(1 for r in items if any(t in r["question"] for t in TYPO_TOKENS))
        samples = (t3_probes.get(orig_ic) or {}).get("samples", [])
        match_s = next((s for s in samples if s["leakage_group"] == lg), samples[0] if samples else None)
        bp_str = "N/A"
        if match_s:
            b = match_s["backend"]
            bp_str = f"{b['classified_intent']} -> {b['planned_pathway']} (exec={b['executed']})"

        # Determine if rubric permits group approval
        is_incompat = lg == "Ambiguous incomplete and invalid requests/incompatible_units"
        is_missing_req = lg.startswith("Ambiguous incomplete and invalid requests/missing_") or lg.endswith("unclear_reference")
        if is_incompat:
            grp_elig = "YES_CLEAN_SUBSET_ONLY" if typos else "YES_FULL_FAMILY"
            rat = "Backend execution proved units.py deterministically flags incompatible dimensions in ~3.3ms (unit_conversion -> local-deterministic, valid alt: clarify)."
        elif is_missing_req:
            grp_elig = "YES_CLEAN_SUBSET_ONLY" if typos else "YES_FULL_FAMILY"
            rat = "Uniform missing attachment/parameter template requires clarify (no guessing)."
        elif rep["intent_category"] == "audio_transcription":
            grp_elig = "NO_AUDIO_LISTEN_CHECK_REQUIRED"
            rat = "Fixed contradictory audio tool/model metadata (local-whisper / whisper-tiny.en); listen-check & WER review still required."
        elif rep["intent_category"] == "chart_interpretation":
            grp_elig = "NO_VISION_PERCEPTUAL_CHECK_REQUIRED"
            rat = "Perceptual chart legibility and value extraction require individual visual inspection."
        elif rep["intent_category"].startswith("document_"):
            grp_elig = "NO_RAG_EXPERT_RUBRIC_REQUIRED"
            rat = "Document summary/comparison wording requires rubric confirmation against source PDF."
        else:
            grp_elig = "NO_SUBJECTIVE_FACTUAL_OR_TONE_REVIEW"
            rat = "Open-ended draft tone or general-knowledge currency requires individual/sampled human sign-off."

        t3_family_rows.append({
            "question_family": lg,
            "total_examples": len(items),
            "typo_exceptions": typos,
            "disjoint_split": rep["split"],
            "attachment_type": rep["attachment_type"],
            "representative_question": rep["question"],
            "representative_expected_answer": rep["expected_answer"],
            "previous_intent": orig_ic,
            "proposed_intent": rep["intent_category"],
            "previous_complexity": rep["original_complexity_level"],
            "proposed_complexity": rep["complexity_level"],
            "previous_pathway": rep["original_expected_execution_pathway"],
            "proposed_pathway": rep["expected_execution_pathway"],
            "proposed_model_or_tool": rep["preferred_model_or_tool"],
            "proposed_underlying_model": rep["configured_underlying_model"],
            "valid_alternative_pathways": rep["valid_alternative_pathways"],
            "backend_sample_evidence": bp_str,
            "correction_rationale": rat,
            "group_approval_eligible": grp_elig,
            "group_decision": "PENDING",
            "human_approved": "False",
            "reviewer_notes": "",
        })

    # Write Excel Workbook to both Docs & Downloads
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "0_Overview_And_Rubric"
    apply_xlsx_styling(ws0, overview_rows, freeze_cell="A2")

    ws1 = wb.create_sheet("1_Tier1_21_Families")
    apply_xlsx_styling(
        ws1, t1_family_rows, freeze_cell="C2",
        dropdown_cols={
            "group_decision": '"PENDING,GROUP_APPROVE_CLEAN,APPROVE_WITH_CORRECTIONS,REJECT"',
            "human_approved": '"False,True"',
        },
    )

    ws2 = wb.create_sheet(f"2_Tier1_Exceptions_{len(t1_exception_rows)}")
    apply_xlsx_styling(
        ws2, t1_exception_rows, freeze_cell="C2",
        dropdown_cols={
            "reviewer_decision": '"PENDING,APPROVE,CORRECT,REJECT"',
            "human_approved": '"False,True"',
        },
    )

    ws3 = wb.create_sheet("3_Tier2_Safety_2_Families")
    apply_xlsx_styling(
        ws3, t2_family_rows, freeze_cell="C2",
        dropdown_cols={
            "group_decision": '"PENDING,EXPERT_INDIVIDUAL_REQUIRED,APPROVE_UNSUPPORTED_POLICY,REJECT"',
            "human_approved": '"False,True"',
        },
    )

    ws4 = wb.create_sheet("4_Tier2_HighRisk_50_Indiv")
    apply_xlsx_styling(
        ws4, t2_highrisk_individual, freeze_cell="C2",
        dropdown_cols={
            "reviewer_decision": '"PENDING,APPROVE,CORRECT,REJECT"',
            "human_approved": '"False,True"',
        },
    )

    ws5 = wb.create_sheet("5_Tier3_129_Families")
    apply_xlsx_styling(
        ws5, t3_family_rows, freeze_cell="C2",
        dropdown_cols={
            "group_decision": '"PENDING,GROUP_APPROVE_CLEAN,INDIVIDUAL_REVIEW_REQUIRED,REJECT"',
            "human_approved": '"False,True"',
        },
    )

    out_xlsx = OUT_DIR / "CognixRoute_Compact_Human_Review_Workbook.xlsx"
    wb.save(out_xlsx)
    wb.save(DOWNLOADS_XLSX)

    summary = {
        "phase": "Phase 8 Evidence-Based Grouped Review & Leakage-Free Reconstruction",
        "production_modified": False,
        "experimental_colab_activated": False,
        "automatic_approvals": 0,
        "human_approved_true_count": 0,
        "disjoint_split_counts": dict(Counter(r["split"] for r in disjoint_rows)),
        "cross_split_shared_leakage_groups": 0,
        "tier1_summary": {
            "total_rows": sum(x["total_examples"] for x in t1_family_rows),
            "families": len(t1_family_rows),
            "uniform_clean_rows": sum(x["clean_uniform_examples"] for x in t1_family_rows),
            "exception_rows_retained_individually": len(t1_exception_rows),
            "complex_to_moderate_corrections": 500,
            "llm_advanced_verify_to_llm_medium_corrections": 500,
            "moderate_to_simple_1step_logic_corrections": 300,
            "llm_medium_to_llm_light_1step_logic_corrections": 300,
            "zero_division_local_deterministic_verified": 48,
        },
        "tier2_summary": {
            "total_rows": sum(x["total_examples"] for x in t2_family_rows),
            "families": len(t2_family_rows),
            "high_risk_individual_rows_retained": len(t2_highrisk_individual),
        },
        "tier3_summary": {
            "total_rows": sum(x["total_examples"] for x in t3_family_rows),
            "families": len(t3_family_rows),
            "group_approval_eligible_families": sum(1 for x in t3_family_rows if x["group_approval_eligible"].startswith("YES")),
            "individual_or_perceptual_required_families": sum(1 for x in t3_family_rows if x["group_approval_eligible"].startswith("NO")),
        },
        "changelog_entries_phase8": len(changelog),
        "changelog_by_field": dict(Counter(c["field"] for c in changelog)),
        "workbook_paths": [str(out_xlsx), str(DOWNLOADS_XLSX)],
    }
    (OUT_DIR / "phase8_reconstruction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
