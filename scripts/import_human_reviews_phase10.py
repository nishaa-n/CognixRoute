#!/usr/bin/env python3
"""Phase 10 Step 2-6: Validate & import human-review decisions from Downloads workbook,
preserve record IDs/reviewer notes/approval provenance, enforce clean-subset
exception exclusion, quarantine all pending/rejected/uncertain/expert-review
records, and emit exact audited datasets and counts.

NEVER auto-approves any remaining pending record.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = Path(os.path.expanduser("~/Downloads/CognixRoute_Compact_Human_Review_Workbook.xlsx"))
PHASE8_SPLITS = ROOT / "docs" / "results" / "dataset_phase8_grouped_review" / "disjoint_dataset_splits"
PHASE7_RECON = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "reconstructed_7500"
ZIP_7500 = Path(os.path.expanduser("~/Downloads/CognixRoute_Training_7500.zip"))
PHASE7_Q = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "human_review_queues"
OUT_DIR = ROOT / "docs" / "results" / "phase10_training"

TYPO_TOKENS = ("Calcluate", "Plase", "Converrt")


def is_true(val) -> bool:
    return str(val or "").strip().lower() == "true"


def norm_dec(val) -> str:
    return str(val or "").strip().upper()


def is_tier1_exception(row: dict) -> str | None:
    q = row["question"]
    lg = row["leakage_group"]
    if any(t in q for t in TYPO_TOKENS):
        return "typo_noise_in_prompt"
    if lg == "Complex multi-step reasoning/3":
        if "40 people" in q:
            return "boundary_exact_multiple_zero_remainder"
        if "41 people" in q:
            return "boundary_first_ceiling_rollover"
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wb_bytes = WORKBOOK.read_bytes()
    wb_sha256 = hashlib.sha256(wb_bytes).hexdigest()
    wb = openpyxl.load_workbook(WORKBOOK, data_only=True)

    # Verify expected sheet schema (Phase 8 reviewed workbook schema)
    expected_sheets = [
        "0_Overview_And_Rubric",
        "1_Tier1_21_Families",
        "2_Tier1_Exceptions_7",
        "3_Tier2_Safety_2_Families",
        "4_Tier2_HighRisk_50_Indiv",
        "5_Tier3_129_Families",
    ]
    assert wb.sheetnames == expected_sheets, f"Unexpected workbook sheets: {wb.sheetnames}"

    # Detect workbook version cleanly
    s1_hdr = list(next(wb["1_Tier1_21_Families"].iter_rows(values_only=True)))
    wb_version = "phase9_evidence_workbook" if "correctness_result" in s1_hdr else "phase8_grouped_workbook"

    # Load all 7,500 base records with Phase 8 family-disjoint splits + Phase 7 objective metadata fixes
    base_rows: list[dict] = []
    for sp in ("training", "validation", "testing"):
        with (PHASE8_SPLITS / f"{sp}_disjoint.csv").open(encoding="utf-8") as f:
            base_rows.extend(csv.DictReader(f))
    assert len(base_rows) == 7500

    # Pending queue membership (4,050 IDs)
    t1_ids = {r["unique_id"] for r in csv.DictReader((PHASE7_Q / "tier_1_machine_verified_1050.csv").open())}
    t2_ids = {r["unique_id"] for r in csv.DictReader((PHASE7_Q / "tier_2_safety_and_high_risk_100.csv").open())}
    t3_ids = {r["unique_id"] for r in csv.DictReader((PHASE7_Q / "tier_3_open_ended_multimodal_2900.csv").open())}
    pending_all_ids = t1_ids | t2_ids | t3_ids
    assert len(pending_all_ids) == 4050

    # Parse Sheet 1 group approvals
    s1_rows = list(wb["1_Tier1_21_Families"].iter_rows(values_only=True))
    s1_hdr = list(s1_rows[0])
    s1_by_fam = {}
    for raw in s1_rows[1:]:
        d = dict(zip(s1_hdr, raw))
        s1_by_fam[d["question_family"]] = d

    # Parse Sheet 2 individual exception approvals
    s2_rows = list(wb["2_Tier1_Exceptions_7"].iter_rows(values_only=True))
    s2_hdr = list(s2_rows[0])
    s2_by_id = {}
    for raw in s2_rows[1:]:
        d = dict(zip(s2_hdr, raw))
        s2_by_id[d["unique_id"]] = d

    # Parse Sheet 3 & 4 (Tier 2 safety)
    s3_rows = list(wb["3_Tier2_Safety_2_Families"].iter_rows(values_only=True))
    s3_hdr = list(s3_rows[0])
    s3_by_fam = {dict(zip(s3_hdr, raw))["question_family"]: dict(zip(s3_hdr, raw)) for raw in s3_rows[1:]}

    s4_rows = list(wb["4_Tier2_HighRisk_50_Indiv"].iter_rows(values_only=True))
    s4_hdr = list(s4_rows[0])
    s4_by_id = {dict(zip(s4_hdr, raw))["unique_id"]: dict(zip(s4_hdr, raw)) for raw in s4_rows[1:]}

    # Parse Sheet 5 (Tier 3 family approvals)
    s5_rows = list(wb["5_Tier3_129_Families"].iter_rows(values_only=True))
    s5_hdr = list(s5_rows[0])
    s5_by_fam = {dict(zip(s5_hdr, raw))["question_family"]: dict(zip(s5_hdr, raw)) for raw in s5_rows[1:]}

    eligible_rows: list[dict] = []
    quarantined_rows: list[dict] = []
    rejected_rows: list[dict] = []
    provenance_anomalies: list[dict] = []

    counts_by_tier = Counter()
    approved_by_family = Counter()
    excluded_exceptions = []

    for r in base_rows:
        nr = dict(r)
        uid = nr["unique_id"]
        lg = nr["leakage_group"]

        if uid not in pending_all_ids:
            # Originally deterministically_validated (3,450)
            nr["approval_status"] = "deterministically_validated"
            nr["human_approved"] = "False"
            nr["review_tier"] = "Deterministic_Core"
            nr["approval_scope"] = "deterministic_oracle"
            nr["approval_workbook_version"] = wb_version
            nr["approval_workbook_sha256"] = wb_sha256
            nr["reviewer_decision"] = "DETERMINISTICALLY_VALIDATED"
            nr["reviewer_notes"] = ""
            eligible_rows.append(nr)
            counts_by_tier["deterministically_validated"] += 1
            continue

        # Pending 4,050 review resolution
        tier_name = "Tier_1" if uid in t1_ids else "Tier_2" if uid in t2_ids else "Tier_3"
        nr["review_tier"] = tier_name
        nr["approval_workbook_version"] = wb_version
        nr["approval_workbook_sha256"] = wb_sha256

        decision = "PENDING"
        approved_flag = False
        notes = ""
        scope = "quarantined_pending"
        # Individual Sheet 2 overrides / resolves exception items
        if uid in s2_by_id:
            s2 = s2_by_id[uid]
            dec = norm_dec(s2.get("reviewer_decision"))
            app = is_true(s2.get("human_approved"))
            notes = str(s2.get("reviewer_notes") or "").strip()
            if dec == "REJECT":
                decision, approved_flag, scope = "REJECT", False, "individual_exception_rejected"
            elif dec == "APPROVE" and app:
                decision, approved_flag, scope = "APPROVE", True, "individual_exception_approved"
                # Respect exact labels signed by reviewer on Sheet 2
                nr["complexity_level"] = str(s2["proposed_complexity"]).strip()
                nr["project_complexity_label"] = nr["complexity_level"]
                nr["expected_execution_pathway"] = str(s2["proposed_pathway"]).strip()
                if lg.startswith("Complex") and "Division by zero" in notes:
                    provenance_anomalies.append({
                        "unique_id": uid,
                        "sheet": "2_Tier1_Exceptions_7",
                        "family": lg,
                        "issue": f"Reviewer note text '{notes}' appears copy-pasted onto a bottle-ceiling boundary example.",
                    })
            else:
                decision, approved_flag, scope = "PENDING", False, "individual_exception_pending"
                if is_tier1_exception(nr):
                    excluded_exceptions.append({"unique_id": uid, "family": lg, "reason": is_tier1_exception(nr)})

        elif uid in t1_ids:
            s1 = s1_by_fam[lg]
            dec = norm_dec(s1.get("group_decision"))
            app = is_true(s1.get("human_approved"))
            elig = str(s1.get("group_approval_eligible") or "")
            notes = str(s1.get("reviewer_notes") or "").strip()
            exc = is_tier1_exception(nr)
            if dec == "REJECT":
                decision, approved_flag, scope = "REJECT", False, "tier1_group_rejected"
            elif dec in ("APPROVE", "GROUP_APPROVE_CLEAN", "APPROVE_WITH_CORRECTIONS") and app and elig.startswith("YES"):
                if exc and elig == "YES_CLEAN_SUBSET_ONLY":
                    # Requirement #4: Clean-subset approvals strictly exclude flagged exceptions!
                    decision, approved_flag, scope = "PENDING", False, "excluded_exception_in_clean_subset"
                    excluded_exceptions.append({"unique_id": uid, "family": lg, "reason": exc})
                else:
                    decision, approved_flag, scope = "APPROVE", True, "tier1_group_clean_subset" if exc is None else "tier1_group_full"
                    # Preserve exact labels signed by human reviewer in workbook
                    nr["intent_category"] = str(s1["proposed_intent"]).strip()
                    nr["complexity_level"] = str(s1["proposed_complexity"]).strip()
                    nr["project_complexity_label"] = nr["complexity_level"]
                    nr["expected_execution_pathway"] = str(s1["proposed_pathway"]).strip()
            else:
                decision, approved_flag, scope = "PENDING", False, "tier1_group_pending"

        elif uid in t2_ids:
            if uid in s4_by_id:
                s4 = s4_by_id[uid]
                dec = norm_dec(s4.get("reviewer_decision"))
                app = is_true(s4.get("human_approved"))
                notes = str(s4.get("reviewer_notes") or "").strip()
                if dec == "REJECT":
                    decision, approved_flag, scope = "REJECT", False, "tier2_highrisk_rejected"
                elif dec == "APPROVE" and app:
                    decision, approved_flag, scope = "APPROVE", True, "tier2_highrisk_individual"
                else:
                    decision, approved_flag, scope = "PENDING", False, "tier2_highrisk_mandatory_pending"
            else:
                s3 = s3_by_fam[lg]
                dec = norm_dec(s3.get("group_decision"))
                app = is_true(s3.get("human_approved"))
                notes = str(s3.get("reviewer_notes") or "").strip()
                decision, approved_flag, scope = (
                    ("APPROVE", True, "tier2_policy_approved")
                    if (dec == "APPROVE" and app)
                    else ("PENDING", False, "tier2_policy_pending")
                )

        elif uid in t3_ids:
            s5 = s5_by_fam[lg]
            dec = norm_dec(s5.get("group_decision"))
            app = is_true(s5.get("human_approved"))
            elig = str(s5.get("group_approval_eligible") or "")
            notes = str(s5.get("reviewer_notes") or "").strip()
            has_typo = any(t in nr["question"] for t in TYPO_TOKENS)
            if dec == "REJECT":
                decision, approved_flag, scope = "REJECT", False, "tier3_group_rejected"
            elif dec in ("APPROVE", "GROUP_APPROVE_CLEAN") and app and elig.startswith("YES"):
                if has_typo:
                    # Strictly exclude flagged typo exceptions from clean-subset approval!
                    decision, approved_flag, scope = "PENDING", False, "excluded_typo_exception_in_clean_subset"
                    excluded_exceptions.append({"unique_id": uid, "family": lg, "reason": "typo_noise_in_prompt"})
                else:
                    decision, approved_flag, scope = "APPROVE", True, "tier3_group_clean_subset"
                    nr["intent_category"] = str(s5["proposed_intent"]).strip()
                    nr["complexity_level"] = str(s5["proposed_complexity"]).strip()
                    nr["project_complexity_label"] = nr["complexity_level"]
                    nr["expected_execution_pathway"] = str(s5["proposed_pathway"]).strip()
                    nr["preferred_model_or_tool"] = str(s5["proposed_model_or_tool"]).strip()
                    nr["configured_underlying_model"] = str(s5["proposed_underlying_model"] or "").strip()
            else:
                decision, approved_flag, scope = "PENDING", False, "tier3_quarantined_pending"

        nr["reviewer_decision"] = decision
        nr["human_approved"] = "True" if approved_flag else "False"
        nr["approval_scope"] = scope
        nr["reviewer_notes"] = notes

        if decision == "REJECT":
            nr["approval_status"] = "rejected"
            rejected_rows.append(nr)
            counts_by_tier[f"{tier_name}_rejected"] += 1
        elif approved_flag:
            nr["approval_status"] = "human_approved"
            nr["review_status"] = "approved"
            nr["requires_human_validation"] = "False"
            eligible_rows.append(nr)
            counts_by_tier[f"{tier_name}_approved"] += 1
            approved_by_family[lg] += 1
        else:
            nr["approval_status"] = "pending_quarantined"
            quarantined_rows.append(nr)
            counts_by_tier[f"{tier_name}_pending"] += 1

    # Write clean CSV exports
    def write_csv(path: Path, data: list[dict]) -> None:
        if not data:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write_csv(OUT_DIR / "eligible_core_dataset.csv", eligible_rows)
    write_csv(OUT_DIR / "quarantined_pending_dataset.csv", quarantined_rows)
    write_csv(OUT_DIR / "rejected_dataset.csv", rejected_rows)

    audit = {
        "workbook_path": str(WORKBOOK),
        "workbook_version": wb_version,
        "workbook_sha256": wb_sha256,
        "automatic_additional_approvals": 0,
        "totals_4050_pending_queue": {
            "approved": counts_by_tier["Tier_1_approved"] + counts_by_tier["Tier_2_approved"] + counts_by_tier["Tier_3_approved"],
            "pending_quarantined": len(quarantined_rows),
            "rejected": len(rejected_rows),
        },
        "totals_7500_full_core": {
            "deterministically_validated": counts_by_tier["deterministically_validated"],
            "human_approved": counts_by_tier["Tier_1_approved"] + counts_by_tier["Tier_2_approved"] + counts_by_tier["Tier_3_approved"],
            "total_eligible": len(eligible_rows),
            "pending_quarantined": len(quarantined_rows),
            "rejected": len(rejected_rows),
        },
        "by_tier": dict(counts_by_tier),
        "approved_by_family": dict(sorted(approved_by_family.items())),
        "excluded_clean_subset_exceptions": excluded_exceptions,
        "provenance_anomalies": provenance_anomalies,
        "eligible_intent_counts": dict(Counter(r["intent_category"] for r in eligible_rows)),
        "eligible_pathway_counts": dict(Counter(r["expected_execution_pathway"] for r in eligible_rows)),
        "eligible_complexity_counts": dict(Counter(r["complexity_level"] for r in eligible_rows)),
        "eligible_risk_counts": dict(Counter(r["risk_level"] for r in eligible_rows)),
        "eligible_split_counts": dict(Counter(r["split"] for r in eligible_rows)),
    }
    (OUT_DIR / "imported_reviews_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
