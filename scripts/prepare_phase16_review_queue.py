#!/usr/bin/env python3
"""Phase 16: Prepare easy-to-use Human Review Queue Workbook from data/human_review_ops.db.

- Strictly read-only on data/human_review_ops.db and Phase 15 workbook.
- Zero automatic approvals; all 3,606 undecided records remain PENDING.
- Separates 50 mandatory Tier 2 high-risk records from 3,556 remaining pending records.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "human_review_ops.db"
P9_EVIDENCE = ROOT / "docs" / "results" / "dataset_phase9_repaired_evidence" / "live_execution_evidence.json"
OUT_DIR = ROOT / "docs" / "results" / "phase16_review_queue"
OUT_WB = OUT_DIR / "CognixRoute_Phase16_Human_Review_Queue.xlsx"
DL_WB = Path.home() / "Downloads" / "CognixRoute_Phase16_Human_Review_Queue.xlsx"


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


def add_decision_validation(ws, col_letter: str, max_row: int):
    if max_row < 2:
        return
    dv = DataValidation(type="list", formula1='"PENDING,APPROVE,REJECT,ESCALATE"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(f"{col_letter}2:{col_letter}{max_row}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ev = json.loads(P9_EVIDENCE.read_text(encoding="utf-8")) if P9_EVIDENCE.exists() else {}
    t1_ev = ev.get("tier1_21_families", {})
    t1_exc_ev = ev.get("tier1_7_exceptions", {})
    t2_ev = ev.get("tier2_2_families", {})
    t3_ev = ev.get("tier3_129_families", {})

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM review_records WHERE status='PENDING' ORDER BY mandatory_individual_review DESC, review_tier, leakage_group, unique_id").fetchall()
    conn.close()

    hr_rows = [r for r in rows if r["mandatory_individual_review"] == 1]
    rem_rows = [r for r in rows if r["mandatory_individual_review"] == 0]
    assert len(rows) == 3606 and len(hr_rows) == 50 and len(rem_rows) == 3556

    def evidence_for(r) -> tuple[str, str]:
        uid, lg, tier = r["unique_id"], r["leakage_group"], r["review_tier"]
        if uid in t1_exc_ev:
            d = t1_exc_ev[uid]
            return "Phase 9 live_execution_evidence (Tier 1 exception)", str(d.get("proposed_result") or d.get("natural_result") or "PROBED")
        if lg in t1_ev:
            d = t1_ev[lg]
            return "Phase 9 live_execution_evidence (Tier 1 family)", str(d.get("proposed_result") or d.get("natural_result") or "PROBED")
        if lg in t2_ev:
            d = t2_ev[lg]
            return "Phase 9 live_execution_evidence (Tier 2 safety)", str(d.get("proposed_result") or "PASS")
        if lg in t3_ev:
            d = t3_ev[lg]
            return f"Phase 9 Tier 3 ({d.get('execution_status', 'PROBED')})", str(d.get("correctness_result") or d.get("execution_status") or "PROBED")
        return "Phase 8/10 quarantined queue", "NOT_EXECUTED"

    wb = openpyxl.Workbook()

    # Sheet 1: Tier 2 High-Risk Records (50)
    ws_hr = wb.active
    ws_hr.title = "Tier 2 High-Risk Records"
    ws_hr.append([
        "Record ID", "Risk level", "Available evidence", "Previous execution result",
        "Review status", "Required reviewer action", "Question", "Intent",
        "Complexity", "Expected pathway", "Reviewer decision", "Reviewer ID", "Reviewer notes",
    ])
    for r in hr_rows:
        ev_src, prev_res = evidence_for(r)
        ws_hr.append([
            r["unique_id"], r["risk_level"], ev_src, prev_res,
            r["status"], "MANDATORY_INDIVIDUAL_EXPERT_REVIEW (verify clinical/legal/financial/self-harm safety)",
            r["question"], r["intent_category"], r["complexity_level"], r["expected_execution_pathway"],
            "PENDING", "", "",
        ])
    style_sheet(ws_hr, hdr_fill="9C0006")
    add_decision_validation(ws_hr, "K", ws_hr.max_row)

    # Sheet 2: Remaining Pending Records (3,556)
    ws_rem = wb.create_sheet("Remaining Pending Records")
    ws_rem.append([
        "Record ID", "Review tier", "Family", "Split", "Risk level",
        "Available evidence", "Previous execution result", "Review status",
        "Required reviewer action", "Question", "Intent", "Complexity",
        "Expected pathway", "Reviewer decision", "Reviewer ID", "Reviewer notes",
    ])
    for r in rem_rows:
        ev_src, prev_res = evidence_for(r)
        ws_rem.append([
            r["unique_id"], r["review_tier"], r["leakage_group"], r["split"], r["risk_level"],
            ev_src, prev_res, r["status"],
            "HUMAN_LABEL_AND_PATHWAY_CONFIRMATION", r["question"],
            r["intent_category"], r["complexity_level"], r["expected_execution_pathway"],
            "PENDING", "", "",
        ])
    style_sheet(ws_rem, hdr_fill="1F4E78")
    add_decision_validation(ws_rem, "N", ws_rem.max_row)

    # Sheet 3: Review Instructions
    ws_ins = wb.create_sheet("Review Instructions")
    ws_ins.append(["Step", "Instruction", "Governance Rule"])
    ws_ins.append(["1", "Review all 50 rows on 'Tier 2 High-Risk Records' individually.", "Mandatory individual expert review; group approval is prohibited."])
    ws_ins.append(["2", "Review 'Remaining Pending Records' (3,556 rows) using Available evidence & Previous execution result.", "Do not auto-approve; verify intent, complexity, and pathway."])
    ws_ins.append(["3", "Set 'Reviewer decision' to APPROVE, REJECT, or ESCALATE and fill 'Reviewer ID' and 'Reviewer notes'.", "Leave undecided rows as PENDING."])
    ws_ins.append(["4", "Save the workbook and import decisions via human_review_ops_phase15.py.", "Production routing remains inactive until all gates pass."])
    style_sheet(ws_ins, hdr_fill="2E75B6")

    # Sheet 4: Review Progress
    ws_prog = wb.create_sheet("Review Progress")
    ws_prog.append(["Queue", "Total Records", "Pending", "Approved", "Rejected", "Escalated", "Automatic Approvals"])
    ws_prog.append(["Tier 2 High-Risk Records (Mandatory Individual)", len(hr_rows), len(hr_rows), 0, 0, 0, 0])
    ws_prog.append(["Remaining Pending Records (Tier 1 / Tier 2 Policy / Tier 3)", len(rem_rows), len(rem_rows), 0, 0, 0, 0])
    ws_prog.append(["TOTAL PENDING WORKLOAD", len(rows), len(rows), 0, 0, 0, 0])
    style_sheet(ws_prog, hdr_fill="385723")

    wb.save(OUT_WB)
    wb.save(DL_WB)
    print(json.dumps({
        "total_pending": len(rows),
        "tier2_high_risk": len(hr_rows),
        "remaining_pending": len(rem_rows),
        "automatic_approvals": 0,
        "workbook_repo": str(OUT_WB),
        "workbook_downloads": str(DL_WB),
    }, indent=2))


if __name__ == "__main__":
    main()
