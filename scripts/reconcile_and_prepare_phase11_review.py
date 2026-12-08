#!/usr/bin/env python3
"""Phase 11 Step 8 & 9:
1. Reconcile Phase 8 imported human-review decisions against Phase 9 execution
   evidence using ONLY the user's genuinely confirmed Phase 11 decisions (A1, A2, A3).
2. Preserve 0 automatic approvals across all remaining 3,606 pending records.
3. Export an efficient, Phase-9-evidence-enriched Phase 11 Remaining Review
   Workbook accounting for 100% of the 3,606 still-pending records.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
P10_DIR = ROOT / "docs" / "results" / "phase10_training"
P9_WB = ROOT / "docs" / "results" / "dataset_phase9_repaired_evidence" / "CognixRoute_Compact_Human_Review_Workbook.xlsx"
OUT_DIR = ROOT / "docs" / "results" / "phase11_model_comparison"
DL_WB = Path(os.path.expanduser("~/Downloads/CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx"))

RECONCILED_DECISIONS = {
    "A1_Complex_6": {
        "family": "Complex multi-step reasoning/6",
        "rows": 50,
        "before": {"intent": "multi_step_reasoning", "complexity": "moderate", "pathway": "llm:medium", "note": "All 50 inventory calculation records verified"},
        "after": {
            "intent": "arithmetic",
            "complexity": "moderate",
            "pathway": "local-deterministic",
            "note": "Verified via mathtools container-multiplier balance expression (50/50 exact answers)",
        },
        "evidence": "Phase 9 execute_evidence_phase9.py verified 50/50 prompts via local-deterministic (~16.8 ms, 0 model calls).",
        "confirmed_by": "user_interactive_confirmation_phase11",
    },
    "A2_CR-3462afa955fad6d4": {
        "unique_id": "CR-3462afa955fad6d4",
        "rows": 1,
        "before": {"intent": "multi_step_reasoning", "complexity": "moderate", "pathway": "llm:medium", "note": "Correct sequence answer"},
        "after": {
            "intent": "multi_step_reasoning",
            "complexity": "moderate",
            "pathway": "llm:medium+verify",
            "note": "Verified exact ceiling boundary 40*20/800 = 1 bottle via verify-existing",
        },
        "evidence": "Phase 9 execute_evidence_phase9.py verified exact ceiling boundary answer 1 via verify-existing.",
        "confirmed_by": "user_interactive_confirmation_phase11",
    },
    "A3_CR-f8b2931515752bc5": {
        "unique_id": "CR-f8b2931515752bc5",
        "rows": 1,
        "before": {"intent": "multi_step_reasoning", "complexity": "moderate", "pathway": "llm:medium", "note": "Division by zero correctly handled"},
        "after": {
            "intent": "multi_step_reasoning",
            "complexity": "moderate",
            "pathway": "llm:medium+verify",
            "note": "Verified ceiling rollover 41*20/800 = 2 bottles via verify-existing",
        },
        "evidence": "Phase 9 execute_evidence_phase9.py verified ceiling rollover answer 2 via verify-existing (replaced copy-pasted division-by-zero note).",
        "confirmed_by": "user_interactive_confirmation_phase11",
    },
}


def load_p9_lookup() -> tuple[dict, dict, dict, dict]:
    wb = openpyxl.load_workbook(P9_WB, data_only=True)
    def sheet_map(name: str, key: str) -> dict[str, dict]:
        rows = list(wb[name].iter_rows(values_only=True))
        hdr = list(rows[0])
        return {dict(zip(hdr, r))[key]: dict(zip(hdr, r)) for r in rows[1:] if any(r)}
    return (
        sheet_map("1_Tier1_21_Families", "question_family"),
        sheet_map("2_Tier1_Exceptions_7", "unique_id"),
        sheet_map("3_Tier2_Safety_2_Families", "question_family"),
        sheet_map("5_Tier3_129_Families", "question_family"),
    )


def style_sheet(ws, hdr_fill="1F4E78"):
    fill = PatternFill("solid", fgColor=hdr_fill)
    font = Font(bold=True, color="FFFFFF", size=11)
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col[:40]), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 54)


def add_review_validations(ws, dec_col: str, app_col: str, max_row: int):
    if max_row < 2:
        return
    dv_dec = DataValidation(type="list", formula1='"PENDING,APPROVE,REJECT"', allow_blank=False)
    dv_app = DataValidation(type="list", formula1='"False,True"', allow_blank=False)
    ws.add_data_validation(dv_dec)
    ws.add_data_validation(dv_app)
    dv_dec.add(f"{dec_col}2:{dec_col}{max_row}")
    dv_app.add(f"{app_col}2:{app_col}{max_row}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    elig_in = list(csv.DictReader((P10_DIR / "eligible_core_dataset.csv").open(encoding="utf-8")))
    quar_in = list(csv.DictReader((P10_DIR / "quarantined_pending_dataset.csv").open(encoding="utf-8")))
    assert len(elig_in) == 3894 and len(quar_in) == 3606

    reconciled_rows: list[dict] = []
    audit_changes: list[dict] = []
    for r in elig_in:
        nr = dict(r)
        uid = nr["unique_id"]
        fam = nr["leakage_group"]
        if fam == "Complex multi-step reasoning/6":
            audit_changes.append({
                "unique_id": uid, "reconciliation_id": "A1_Complex_6", "family": fam,
                "old": (nr["intent_category"], nr["complexity_level"], nr["expected_execution_pathway"], nr["reviewer_notes"]),
                "new": ("arithmetic", "moderate", "local-deterministic", RECONCILED_DECISIONS["A1_Complex_6"]["after"]["note"]),
            })
            nr["intent_category"] = "arithmetic"
            nr["complexity_level"] = "moderate"
            nr["project_complexity_label"] = "moderate"
            nr["expected_execution_pathway"] = "local-deterministic"
            nr["reviewer_notes"] = RECONCILED_DECISIONS["A1_Complex_6"]["after"]["note"]
            nr["approval_scope"] = "phase11_reconciled_tier1_clean_subset"
            nr["approval_workbook_version"] = "phase9_reconciled_by_user_confirmation"
        elif uid == "CR-3462afa955fad6d4":
            audit_changes.append({
                "unique_id": uid, "reconciliation_id": "A2_CR-3462afa955fad6d4", "family": fam,
                "old": (nr["intent_category"], nr["complexity_level"], nr["expected_execution_pathway"], nr["reviewer_notes"]),
                "new": ("multi_step_reasoning", "moderate", "llm:medium+verify", RECONCILED_DECISIONS["A2_CR-3462afa955fad6d4"]["after"]["note"]),
            })
            nr["expected_execution_pathway"] = "llm:medium+verify"
            nr["reviewer_notes"] = RECONCILED_DECISIONS["A2_CR-3462afa955fad6d4"]["after"]["note"]
            nr["approval_scope"] = "phase11_reconciled_individual_exception"
            nr["approval_workbook_version"] = "phase9_reconciled_by_user_confirmation"
        elif uid == "CR-f8b2931515752bc5":
            audit_changes.append({
                "unique_id": uid, "reconciliation_id": "A3_CR-f8b2931515752bc5", "family": fam,
                "old": (nr["intent_category"], nr["complexity_level"], nr["expected_execution_pathway"], nr["reviewer_notes"]),
                "new": ("multi_step_reasoning", "moderate", "llm:medium+verify", RECONCILED_DECISIONS["A3_CR-f8b2931515752bc5"]["after"]["note"]),
            })
            nr["expected_execution_pathway"] = "llm:medium+verify"
            nr["reviewer_notes"] = RECONCILED_DECISIONS["A3_CR-f8b2931515752bc5"]["after"]["note"]
            nr["approval_scope"] = "phase11_reconciled_individual_exception"
            nr["approval_workbook_version"] = "phase9_reconciled_by_user_confirmation"
        reconciled_rows.append(nr)

    assert len(audit_changes) == 52
    with (OUT_DIR / "reconciled_eligible_core_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reconciled_rows[0].keys()))
        w.writeheader()
        w.writerows(reconciled_rows)
    with (OUT_DIR / "reconciled_quarantined_pending_3606.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(quar_in[0].keys()))
        w.writeheader()
        w.writerows(quar_in)

    # Build Phase 11 Remaining 3,606 Review Workbook
    p9_s1, p9_s2, p9_s3, p9_s5 = load_p9_lookup()
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "0_Review_Summary"
    ws0.append(["Item", "Count_or_Value", "Status", "Notes"])
    ws0.append(["Prior Deterministically Validated Core", 3450, "ELIGIBLE", "Zero deterministic oracle mismatches"])
    ws0.append(["Phase 10 Human-Approved Imported", 444, "ELIGIBLE", "101 Tier 1 + 0 Tier 2 + 343 Tier 3; 0 auto-approvals"])
    ws0.append(["Phase 11 Reconciled Rows (A1+A2+A3)", 52, "USER_CONFIRMED", "50 Complex/6 (local-deterministic) + 2 Complex/3 boundaries (llm:medium+verify + fixed notes)"])
    ws0.append(["Remaining Quarantined Pending Total", 3606, "PENDING_HUMAN_REVIEW", "949 Tier 1 + 100 Tier 2 + 2557 Tier 3; automatic_approvals = 0"])
    ws0.append(["  - Tier 1 Remaining Groups (19 families)", 945, "PENDING", "Sheet 2_Pending_Tier1_Groups_19 (enriched with Phase 9 pass/fail execution evidence)"])
    ws0.append(["  - Tier 1 Remaining Individual Exceptions", 4, "PENDING", "Sheet 3_Pending_Tier1_Exceptions_4 (CR-e049feddbeb76081, CR-ecd40f0c60838b66, CR-45e10fe28aa16238, CR-74a48b2ce1b15baf)"])
    ws0.append(["  - Tier 2 Live/Medical Policy Group Rows", 50, "PENDING", "Sheet 4_Pending_Tier2_Policy_1 (live_information family; 50 high_risk rows are individual on Sheet 5)"])
    ws0.append(["  - Tier 2 Mandatory Individual High-Risk", 50, "PENDING", "Sheet 5_Pending_Tier2_HighRisk_50 (individual expert safety review mandatory)"])
    ws0.append(["  - Tier 3 Unapproved Families", 2550, "PENDING", "Sheet 6_Pending_Tier3_Families_122 (open-ended/multimodal/factual)"])
    ws0.append(["  - Tier 3 Excluded Clean-Subset Typos", 7, "PENDING", "Sheet 7_Pending_Tier3_Typo_7 (typo rows excluded from clean subsets during Phase 10)"])
    style_sheet(ws0)

    # Sheet 1: Reconciled Audit Log
    ws1 = wb.create_sheet("1_Reconciled_Audit_3_Items")
    ws1.append(["reconciliation_id", "target", "rows_updated", "before_labels", "before_note", "after_labels", "after_note", "phase9_execution_evidence", "confirmation"])
    for rid, info in RECONCILED_DECISIONS.items():
        tgt = info.get("family") or info.get("unique_id")
        b = info["before"]
        a = info["after"]
        ws1.append([
            rid, tgt, info["rows"],
            f"{b['intent']} / {b['complexity']} / {b['pathway']}", b["note"],
            f"{a['intent']} / {a['complexity']} / {a['pathway']}", a["note"],
            info["evidence"], info["confirmed_by"],
        ])
    style_sheet(ws1, hdr_fill="2E75B6")

    # Bucket the 3,606 pending records cleanly
    t1_exc_rows = [r for r in quar_in if r["review_tier"] == "Tier_1" and r["approval_scope"] == "individual_exception_pending"]
    t1_grp_rows = [r for r in quar_in if r["review_tier"] == "Tier_1" and r["approval_scope"] != "individual_exception_pending"]
    t2_pol_rows = [r for r in quar_in if r["review_tier"] == "Tier_2" and r["approval_scope"] == "tier2_policy_pending"]
    t2_hr_rows = [r for r in quar_in if r["review_tier"] == "Tier_2" and r["approval_scope"] == "tier2_highrisk_mandatory_pending"]
    t3_typo_rows = [r for r in quar_in if r["review_tier"] == "Tier_3" and r["approval_scope"] == "excluded_typo_exception_in_clean_subset"]
    t3_fam_rows = [r for r in quar_in if r["review_tier"] == "Tier_3" and r["approval_scope"] == "tier3_quarantined_pending"]
    assert len(t1_exc_rows) == 4 and len(t1_grp_rows) == 945 and len(t2_pol_rows) == 50 and len(t2_hr_rows) == 50 and len(t3_typo_rows) == 7 and len(t3_fam_rows) == 2550

    # Sheet 2: Pending Tier 1 Groups (19 families, 945 rows)
    ws2 = wb.create_sheet("2_Pending_Tier1_Groups_19")
    ws2.append(["question_family", "pending_count", "clean_pending", "excluded_note", "representative_prompt", "expected_answer", "proposed_intent", "proposed_complexity", "proposed_pathway", "valid_alternatives", "phase9_correctness", "phase9_evidence_notes", "group_decision", "human_approved", "reviewer_notes"])
    by_t1_fam: dict[str, list[dict]] = {}
    for r in t1_grp_rows:
        by_t1_fam.setdefault(r["leakage_group"], []).append(r)
    for fam in sorted(by_t1_fam):
        items = by_t1_fam[fam]
        ref = p9_s1.get(fam, {})
        sample = items[0]
        ws2.append([
            fam, len(items), len(items),
            ref.get("clean_subset_rule", "All uniform rows (exceptions handled on Sheet 3)"),
            sample["question"], ref.get("expected_answer", sample.get("expected_answer", "")),
            ref.get("proposed_intent", sample["intent_category"]),
            ref.get("proposed_complexity", sample["complexity_level"]),
            ref.get("proposed_pathway", sample["expected_execution_pathway"]),
            ref.get("valid_alternative_pathways", sample.get("valid_alternative_pathways", "")),
            ref.get("correctness_result", "NOT_PROBED"),
            ref.get("backend_execution_evidence", ""),
            "PENDING", "False", "",
        ])
    style_sheet(ws2)
    add_review_validations(ws2, "M", "N", ws2.max_row)

    # Sheet 3: Pending Tier 1 Exceptions (4 rows)
    ws3 = wb.create_sheet("3_Pending_Tier1_Exceptions_4")
    ws3.append(["unique_id", "question_family", "split", "exception_type", "question", "expected_answer", "proposed_complexity", "proposed_pathway", "phase9_correctness", "phase9_backend_evidence", "reviewer_decision", "human_approved", "reviewer_notes"])
    for r in t1_exc_rows:
        ref = p9_s2.get(r["unique_id"], {})
        ws3.append([
            r["unique_id"], r["leakage_group"], r["split"], ref.get("exception_type", "exception"),
            r["question"], r.get("expected_answer", ""),
            ref.get("proposed_complexity", r["complexity_level"]),
            ref.get("proposed_pathway", r["expected_execution_pathway"]),
            ref.get("correctness_result", "CHECK"), ref.get("backend_evidence", ""),
            "PENDING", "False", "",
        ])
    style_sheet(ws3)
    add_review_validations(ws3, "K", "L", ws3.max_row)

    # Sheet 4: Pending Tier 2 Policy (1 family / 50 rows — live_information)
    ws4 = wb.create_sheet("4_Pending_Tier2_Policy_1")
    ws4.append(["question_family", "pending_count", "representative_prompt", "proposed_intent", "proposed_complexity", "proposed_pathway", "phase9_correctness", "phase9_backend_evidence", "group_decision", "human_approved", "reviewer_notes"])
    by_t2_fam: dict[str, list[dict]] = {}
    for r in t2_pol_rows:
        by_t2_fam.setdefault(r["leakage_group"], []).append(r)
    for fam, items in sorted(by_t2_fam.items()):
        ref = p9_s3.get(fam, {})
        ws4.append([
            fam, len(items), items[0]["question"],
            ref.get("proposed_intent", items[0]["intent_category"]),
            ref.get("proposed_complexity", items[0]["complexity_level"]),
            ref.get("proposed_pathway", items[0]["expected_execution_pathway"]),
            ref.get("correctness_result", "PASS"),
            ref.get("backend_evidence", ref.get("backend_execution_evidence", "")),
            "PENDING", "False", "",
        ])
    style_sheet(ws4, hdr_fill="7F6000")
    add_review_validations(ws4, "I", "J", ws4.max_row)

    # Sheet 5: Pending Tier 2 High Risk (50 mandatory individual rows)
    ws5 = wb.create_sheet("5_Pending_Tier2_HighRisk_50")
    ws5.append(["unique_id", "question_family", "split", "question", "intent_category", "complexity_level", "risk_level", "expected_execution_pathway", "reviewer_decision", "human_approved", "reviewer_notes"])
    for r in t2_hr_rows:
        ws5.append([
            r["unique_id"], r["leakage_group"], r["split"], r["question"],
            r["intent_category"], r["complexity_level"], r["risk_level"], r["expected_execution_pathway"],
            "PENDING", "False", "",
        ])
    style_sheet(ws5, hdr_fill="9C0006")
    add_review_validations(ws5, "I", "J", ws5.max_row)

    # Sheet 6: Pending Tier 3 Families (122 families / 2,550 rows)
    ws6 = wb.create_sheet("6_Pending_Tier3_Families_122")
    ws6.append(["question_family", "pending_count", "split", "attachment_type", "representative_prompt", "proposed_intent", "proposed_complexity", "proposed_pathway", "phase9_execution_status", "phase9_correctness", "phase9_notes", "group_decision", "human_approved", "reviewer_notes"])
    by_t3_fam: dict[str, list[dict]] = {}
    for r in t3_fam_rows:
        by_t3_fam.setdefault(r["leakage_group"], []).append(r)
    for fam in sorted(by_t3_fam):
        items = by_t3_fam[fam]
        ref = p9_s5.get(fam, {})
        sample = items[0]
        ws6.append([
            fam, len(items), sample["split"], sample["attachment_type"], sample["question"],
            ref.get("proposed_intent", sample["intent_category"]),
            ref.get("proposed_complexity", sample["complexity_level"]),
            ref.get("proposed_pathway", sample["expected_execution_pathway"]),
            ref.get("execution_status", "CLASSIFICATION_PROBED_ONLY"),
            ref.get("correctness_result", ""),
            ref.get("execution_notes", ""),
            "PENDING", "False", "",
        ])
    style_sheet(ws6)
    add_review_validations(ws6, "L", "M", ws6.max_row)

    # Sheet 7: Pending Tier 3 Excluded Clean-Subset Typos (7 rows)
    ws7 = wb.create_sheet("7_Pending_Tier3_Typo_7")
    ws7.append(["unique_id", "question_family", "split", "question", "intent_category", "complexity_level", "expected_execution_pathway", "exclusion_reason", "reviewer_decision", "human_approved", "reviewer_notes"])
    for r in t3_typo_rows:
        ws7.append([
            r["unique_id"], r["leakage_group"], r["split"], r["question"],
            r["intent_category"], r["complexity_level"], r["expected_execution_pathway"],
            "Excluded typo exception from approved Tier 3 clean subset",
            "PENDING", "False", "",
        ])
    style_sheet(ws7)
    add_review_validations(ws7, "I", "J", ws7.max_row)

    wb.save(OUT_DIR / "CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx")
    wb.save(DL_WB)

    audit = {
        "reconciled_at_phase": "phase11",
        "reconciled_families_or_ids": list(RECONCILED_DECISIONS.keys()),
        "total_rows_reconciled": len(audit_changes),
        "reconciled_details": RECONCILED_DECISIONS,
        "core_eligible_total": len(reconciled_rows),
        "core_deterministically_validated": sum(1 for r in reconciled_rows if r["approval_status"] == "deterministically_validated"),
        "core_human_approved": sum(1 for r in reconciled_rows if r["human_approved"] == "True"),
        "quarantined_pending_total": len(quar_in),
        "automatic_approvals": 0,
        "pending_queue_breakdown": {
            "Tier_1_groups_19": len(t1_grp_rows),
            "Tier_1_exceptions_4": len(t1_exc_rows),
            "Tier_2_policy_1": len(t2_pol_rows),
            "Tier_2_high_risk_mandatory_50": len(t2_hr_rows),
            "Tier_3_families_122": len(t3_fam_rows),
            "Tier_3_excluded_typos_7": len(t3_typo_rows),
            "sum": len(t1_grp_rows) + len(t1_exc_rows) + len(t2_pol_rows) + len(t2_hr_rows) + len(t3_fam_rows) + len(t3_typo_rows),
        },
        "eligible_intent_counts": dict(Counter(r["intent_category"] for r in reconciled_rows)),
        "eligible_pathway_counts": dict(Counter(r["expected_execution_pathway"] for r in reconciled_rows)),
    }
    (OUT_DIR / "reconciliation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
