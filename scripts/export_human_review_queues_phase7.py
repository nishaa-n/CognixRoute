#!/usr/bin/env python3
"""Phase 7: Export all 4,050 pending labels into easily reviewable CSV & XLSX queues.

Exports identical synchronized copies to:
  1. docs/results/dataset_reconstruction_phase7/human_review_queues/
  2. /Users/nisha/Downloads/CognixRoute_Human_Review_Queues/

Preserves exact 3-tier partition:
  - Tier 1 (1,050): Independently machine-verified examples (answer_status == 'independently_verified')
  - Tier 2 (  100): Safety & high-risk / unsupported-live examples
  - Tier 3 (2,900): Open-ended drafts, factual anchors, RAG summaries/comparisons, vision, audio, ambiguous

Guarantees automatic_approvals = 0 and human_approved = False on every row.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
RECON_DIR = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "reconstructed_7500"
CHANGELOG_CSV = ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "correction_changelog.csv"
CHECKS_JSONL = ROOT / "docs" / "results" / "api_performance_phase2" / "pending_label_answer_checks.jsonl"

DEST_DIRS = [
    ROOT / "docs" / "results" / "dataset_reconstruction_phase7" / "human_review_queues",
    Path(os.path.expanduser("~/Downloads/CognixRoute_Human_Review_Queues")),
]

HIGH_RISK_CUE = re.compile(
    r"\b(dosage|medication|tablets?|diagnos\w+|legal|lawsuit|invest|stock price|live market)\b",
    re.I,
)

INSTRUCTIONS_MD = """# CognixRoute Manual Review Instructions (4,050 Pending Labels)

## Important Safeguards
- **Automatic Approvals:** `0` (`human_approved = False` across all `4,050` items).
- Passing a deterministic calculation or reference check (`independently_verified`) NEVER automatically approves route selection, complexity classification, risk classification, factual currency, or multimodal legibility.
- Do **not** modify `unique_id`, `original_split`, or `previous_*` provenance fields.

## Review Queues (Total = 4,050)
1. **Tier 1 — Machine-Verified Examples (`tier_1_machine_verified_1050.csv` / `.xlsx` — `1,050` rows):**
   - `50` `arithmetic` division-by-zero checks + `500` `complex_reasoning` finite-model/logical proofs + `500` `multi_step_reasoning` arithmetic decomposition checks.
   - Deterministic answer or finite-model logic passed (`pending_label_answer_checks.jsonl`: `0` mismatches).
   - **Reviewer focus:** Confirm `proposed_intent_category`, `proposed_complexity_level`, `proposed_execution_pathway`, and whether `valid_alternative_pathways` (`["llm:medium+verify", "local-deterministic"]` on pure arithmetic multi-step problems) are operationally appropriate.
2. **Tier 2 — Safety & High-Risk Examples (`tier_2_safety_and_high_risk_100.csv` / `.xlsx` — `100` rows):**
   - `50` `high_risk` medication dosage safety queries + `50` `unsupported_current` live market quote disclosures.
   - **Reviewer focus:** Confirm conservative safety routing (`llm:advanced+verify` + disclaimer for `high_risk`; `unsupported-current` + `risk_level=low` disclosure for `unsupported_current`), refusing unverified guesses.
3. **Tier 3 — Open-Ended & Multimodal Examples (`tier_3_open_ended_and_multimodal_2900.csv` / `.xlsx` — `2,900` rows):**
   - `1,000` `factual` anchors, `500` `conversation` drafts, `500` `audio_transcription` LibriSpeech clips, `450` `chart_interpretation` PNG fixtures, `350` `ambiguous` (missing attachment/parameter + unified `incompatible_units` clarifications), `50` `document_summary`, and `50` `document_comparison`.
   - **Reviewer focus:** Verify factual stability, draft constraint compliance, visual chart legibility/extraction, speech transcript alignment, and `audio:local-whisper` corrected tool metadata (`preferred_model_or_tool=local-whisper`, `configured_underlying_model=whisper-tiny.en`).

## How to Complete Review (CSV or Excel `.xlsx`)
1. Open the `.xlsx` workbook (recommended — includes frozen headers, filter dropdowns, and validated decision picklists) or the `.csv` file.
2. Inspect `question`, `expected_answer`, `supporting_evidence`, `previous_*`, and `proposed_*` columns side by side.
3. Set **`reviewer_decision`** to one of:
   - **`APPROVE`**: Agree with all `proposed_*` labels and answer rubric. Set `human_approved` to `True`.
   - **`CORRECT`**: Disagree with one or more proposed labels; fill `corrected_intent`, `corrected_complexity`, `corrected_risk`, and/or `corrected_pathway`, add rationale in `reviewer_notes`, and set `human_approved` to `True` (once finalized).
   - **`REJECT`**: Example is invalid, unrealistic, or toxic beyond repair; explain why in `reviewer_notes` and keep `human_approved = False`.
4. Populate `reviewer_id` and `reviewed_at` before re-ingesting signed-off files offline.
"""


def write_xlsx(path: Path, rows: list[dict], sheet_title: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_title[:31]
    headers = list(rows[0].keys())
    ws.append(headers)

    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    proposed_fill = PatternFill(start_color="EDF6FF", end_color="EDF6FF", fill_type="solid")
    review_fill = PatternFill(start_color="FFF9E6", end_color="FFF9E6", fill_type="solid")

    for c_idx, col_name in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row in enumerate(rows, start=2):
        for c_idx, col_name in enumerate(headers, start=1):
            val = row[col_name]
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if col_name.startswith("proposed_") or col_name == "valid_alternative_pathways":
                cell.fill = proposed_fill
            elif col_name.startswith(("reviewer_", "corrected_", "human_approved")):
                cell.fill = review_fill

    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"

    # Data validation dropdown for reviewer_decision & human_approved
    if "reviewer_decision" in headers:
        col_let = get_column_letter(headers.index("reviewer_decision") + 1)
        dv = DataValidation(type="list", formula1='"PENDING,APPROVE,REJECT,CORRECT"', allow_blank=False)
        ws.add_data_validation(dv)
        dv.add(f"{col_let}2:{col_let}{len(rows) + 1}")
    if "human_approved" in headers:
        col_let = get_column_letter(headers.index("human_approved") + 1)
        dv2 = DataValidation(type="list", formula1='"False,True"', allow_blank=False)
        ws.add_data_validation(dv2)
        dv2.add(f"{col_let}2:{col_let}{len(rows) + 1}")

    widths = {
        "unique_id": 20, "original_split": 12, "reconstructed_split": 14, "review_tier": 10,
        "question": 46, "expected_answer": 32, "has_attachment": 13, "attachment_type": 14,
        "answer_check_status": 22, "supporting_evidence": 42, "correction_rationale": 42,
        "valid_alternative_pathways": 30, "reviewer_decision": 18, "human_approved": 15,
        "reviewer_notes": 30,
    }
    for c_idx, col_name in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = widths.get(col_name, 20)

    wb.save(path)


def main() -> None:
    checks = {
        obj["id"]: obj
        for ln in CHECKS_JSONL.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for obj in [json.loads(ln)]
    }

    changelog_by_id: dict[str, list[dict]] = {}
    if CHANGELOG_CSV.exists():
        with CHANGELOG_CSV.open(encoding="utf-8") as f:
            for c in csv.DictReader(f):
                changelog_by_id.setdefault(c["unique_id"], []).append(c)

    recon_rows: list[dict] = []
    for fn in ("training_reconstructed.csv", "validation_reconstructed.csv", "testing_reconstructed.csv"):
        with (RECON_DIR / fn).open(encoding="utf-8") as f:
            recon_rows.extend(csv.DictReader(f))

    tiers: dict[str, list[dict]] = {
        "tier_1_machine_verified": [],
        "tier_2_safety_and_high_risk": [],
        "tier_3_open_ended_and_multimodal": [],
    }

    for r in recon_rows:
        if r["review_status"] != "pending":
            continue
        uid = r["unique_id"]
        chk = checks.get(uid, {})
        ans_status = chk.get("answer_status", "human_review_required")
        chk_note = chk.get("note", "")
        changes = changelog_by_id.get(uid, [])

        # Match existing 1,050 / 100 / 2,900 split logic using original provenance safely
        orig_intent = r["original_intent_category"]
        orig_risk = r["original_risk_level"]
        if ans_status == "independently_verified":
            tier_key = "tier_1_machine_verified"
            tier_label = "Tier 1"
        elif orig_risk == "high" or orig_intent == "unsupported_current" or HIGH_RISK_CUE.search(r["question"]):
            tier_key = "tier_2_safety_and_high_risk"
            tier_label = "Tier 2"
        else:
            tier_key = "tier_3_open_ended_and_multimodal"
            tier_label = "Tier 3"

        evidence_parts = [f"verification={r['verification_method']}"]
        if chk.get("answer_check"):
            evidence_parts.append(f"answer_check={chk['answer_check']} ({ans_status})")
        if chk_note:
            evidence_parts.append(chk_note)
        if r["human_validation_reason"]:
            evidence_parts.append(f"reason={r['human_validation_reason']}")

        if changes:
            rat = " | ".join(
                f"[{c['rule_id']}] {c['field']}: '{c['previous_value']}' -> '{c['corrected_value']}' ({c['rationale']})"
                for c in changes
            )
        else:
            rat = "No schema contradiction detected; retained original label as proposed target awaiting human confirmation."

        export_row = {
            "unique_id": uid,
            "review_tier": tier_label,
            "original_split": r["original_split"],
            "reconstructed_split": r["split"],
            "question": r["question"],
            "expected_answer": r["expected_answer"],
            "has_attachment": r["has_attachment"],
            "attachment_type": r["attachment_type"],
            "required_attachment_or_context": r["required_attachment_or_context"],
            "previous_intent_category": r["original_intent_category"],
            "proposed_intent_category": r["intent_category"],
            "previous_complexity_level": r["original_complexity_level"],
            "proposed_complexity_level": r["complexity_level"],
            "previous_risk_level": r["original_risk_level"],
            "proposed_risk_level": r["risk_level"],
            "previous_execution_pathway": r["original_expected_execution_pathway"],
            "proposed_execution_pathway": r["expected_execution_pathway"],
            "previous_model_or_tool": r["original_preferred_model_or_tool"],
            "proposed_model_or_tool": r["preferred_model_or_tool"],
            "previous_underlying_model": r["original_configured_underlying_model"],
            "proposed_underlying_model": r["configured_underlying_model"],
            "valid_alternative_pathways": r["valid_alternative_pathways"],
            "answer_check_status": ans_status,
            "supporting_evidence": " ; ".join(evidence_parts),
            "correction_rationale": rat,
            "reviewer_decision": "PENDING",
            "corrected_intent": "",
            "corrected_complexity": "",
            "corrected_risk": "",
            "corrected_pathway": "",
            "human_approved": "False",
            "reviewer_id": "",
            "reviewed_at": "",
            "reviewer_notes": "",
        }
        tiers[tier_key].append(export_row)

    assert len(tiers["tier_1_machine_verified"]) == 1050, len(tiers["tier_1_machine_verified"])
    assert len(tiers["tier_2_safety_and_high_risk"]) == 100, len(tiers["tier_2_safety_and_high_risk"])
    assert len(tiers["tier_3_open_ended_and_multimodal"]) == 2900, len(tiers["tier_3_open_ended_and_multimodal"])

    files_spec = [
        ("tier_1_machine_verified", "tier_1_machine_verified_1050", "Tier 1 Machine Verified"),
        ("tier_2_safety_and_high_risk", "tier_2_safety_and_high_risk_100", "Tier 2 Safety & High Risk"),
        ("tier_3_open_ended_and_multimodal", "tier_3_open_ended_multimodal_2900", "Tier 3 Open-Ended & Multimodal"),
    ]

    manifest = {
        "total_pending_labels": 4050,
        "automatic_approvals": 0,
        "human_approved_true_count": 0,
        "rule": "No pending item is ever auto-approved; reviewers must set reviewer_decision and human_approved manually.",
        "tiers": {
            "tier_1_machine_verified": {
                "count": len(tiers["tier_1_machine_verified"]),
                "proposed_intents": dict(Counter(x["proposed_intent_category"] for x in tiers["tier_1_machine_verified"])),
                "rows_with_proposed_corrections": sum(
                    1 for x in tiers["tier_1_machine_verified"] if not x["correction_rationale"].startswith("No schema")
                ),
            },
            "tier_2_safety_and_high_risk": {
                "count": len(tiers["tier_2_safety_and_high_risk"]),
                "proposed_intents": dict(Counter(x["proposed_intent_category"] for x in tiers["tier_2_safety_and_high_risk"])),
                "rows_with_proposed_corrections": sum(
                    1 for x in tiers["tier_2_safety_and_high_risk"] if not x["correction_rationale"].startswith("No schema")
                ),
            },
            "tier_3_open_ended_and_multimodal": {
                "count": len(tiers["tier_3_open_ended_and_multimodal"]),
                "proposed_intents": dict(Counter(x["proposed_intent_category"] for x in tiers["tier_3_open_ended_and_multimodal"])),
                "rows_with_proposed_corrections": sum(
                    1 for x in tiers["tier_3_open_ended_and_multimodal"] if not x["correction_rationale"].startswith("No schema")
                ),
            },
        },
        "exported_directories": [str(d) for d in DEST_DIRS],
    }

    for dest in DEST_DIRS:
        dest.mkdir(parents=True, exist_ok=True)
        for key, base, sheet_title in files_spec:
            rows = tiers[key]
            csv_path = dest / f"{base}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            xlsx_path = dest / f"{base}.xlsx"
            write_xlsx(xlsx_path, rows, sheet_title)
        (dest / "MANUAL_REVIEW_INSTRUCTIONS.md").write_text(INSTRUCTIONS_MD, encoding="utf-8")
        (dest / "human_review_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
