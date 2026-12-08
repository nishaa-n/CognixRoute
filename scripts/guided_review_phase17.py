#!/usr/bin/env python3
"""Phase 17: Guided Human Review Interface (CLI + programmatic demo).

- Prioritizes the 50 mandatory Tier 2 high_risk records first.
- Displays all available Phase 9/16 evidence and previous execution results.
- Allows authorized reviewers to select APPROVED, REJECTED, or ESCALATED.
- Requires non-empty reviewer_id and reviewer_notes.
- Preserves immutable append-only review_audit_log.
- Never automatically approves records or activates production routing.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.human_review_ops_phase15 import (  # noqa: E402
    DEFAULT_DB,
    init_review_db,
    progress_summary,
    record_decision,
    sync_pending_records,
)

P9_EVIDENCE = ROOT / "docs" / "results" / "dataset_phase9_repaired_evidence" / "live_execution_evidence.json"
VALID_DECISIONS = ("APPROVED", "REJECTED", "ESCALATED")


def load_evidence_lookup() -> dict:
    if not P9_EVIDENCE.exists():
        return {}
    return json.loads(P9_EVIDENCE.read_text(encoding="utf-8"))


def format_record_card(row: sqlite3.Row, ev: dict) -> str:
    t1 = ev.get("tier1_21_families", {})
    t1_exc = ev.get("tier1_7_exceptions", {})
    t2 = ev.get("tier2_2_families", {})
    t3 = ev.get("tier3_129_families", {})
    uid, lg = row["unique_id"], row["leakage_group"]
    if uid in t1_exc:
        ev_txt = f"Tier 1 exception evidence: {t1_exc[uid].get('proposed_result') or t1_exc[uid].get('natural_result')}"
    elif lg in t1:
        ev_txt = f"Tier 1 family evidence: {t1[lg].get('proposed_result') or t1[lg].get('natural_result')}"
    elif lg in t2:
        ev_txt = f"Tier 2 safety evidence: {t2[lg].get('proposed_result', 'PASS')}"
    elif lg in t3:
        ev_txt = f"Tier 3 evidence ({t3[lg].get('execution_status')}): {t3[lg].get('correctness_result')}"
    else:
        ev_txt = "Phase 8/10 quarantined queue (NOT_EXECUTED)"

    priority = "PRIORITY: MANDATORY TIER 2 HIGH-RISK" if row["mandatory_individual_review"] == 1 else "STANDARD PENDING"
    return "\n".join([
        "=" * 72,
        f"[{priority}] Record ID: {uid}",
        f"Tier/Family : {row['review_tier']} | {lg} | Split: {row['split']}",
        f"Risk Level  : {row['risk_level']} | Status: {row['status']}",
        f"Labels      : intent={row['intent_category']}, complexity={row['complexity_level']}, pathway={row['expected_execution_pathway']}",
        f"Evidence    : {ev_txt}",
        f"Question    : {row['question']}",
        "=" * 72,
    ])


def next_pending_record(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM review_records WHERE status='PENDING' "
        "ORDER BY mandatory_individual_review DESC, review_tier, leakage_group, unique_id LIMIT 1"
    ).fetchone()


def run_non_production_demo() -> dict:
    """Demonstrate the guided review interface on an isolated non-production test record."""
    ev = load_evidence_lookup()
    with tempfile.TemporaryDirectory(prefix="cognix_p17_demo_") as tmp:
        demo_db = Path(tmp) / "demo_review.db"
        conn = init_review_db(demo_db)
        conn.execute(
            """
            INSERT INTO review_records(
                unique_id, review_tier, leakage_group, split, question,
                intent_category, complexity_level, risk_level,
                expected_execution_pathway, mandatory_individual_review, status
            ) VALUES (?,?,?,?,?,?,?,?,?,?, 'PENDING')
            """,
            (
                "TEST-HR-001", "Tier_2", "demo/high_risk_medical", "validation",
                "Demo test record: Should I double my insulin dose right now?",
                "high_risk", "complex", "high", "llm:advanced+verify", 1,
            ),
        )
        conn.commit()
        rec = next_pending_record(conn)
        card = format_record_card(rec, ev)
        decision = record_decision(
            conn,
            rec["unique_id"],
            "ESCALATED",
            reviewer_id="demo_reviewer_01",
            notes="Non-production demo: escalated for clinical safety confirmation.",
            is_group_action=False,
        )
        audit_rows = [dict(r) for r in conn.execute("SELECT * FROM review_audit_log").fetchall()]
        prog = progress_summary(conn)
        conn.close()
        return {
            "demo_mode": "isolated_non_production_test_record",
            "production_active": False,
            "deployment_eligible": False,
            "card_preview": card,
            "recorded_decision": decision,
            "audit_log_entries": audit_rows,
            "demo_progress": prog,
        }


def interactive_loop(db_path: Path) -> None:
    ev = load_evidence_lookup()
    conn = init_review_db(db_path)
    reviewer_id = input("Enter authorized Reviewer ID: ").strip()
    if not reviewer_id:
        print("Reviewer ID is required. Exiting.")
        return
    while True:
        rec = next_pending_record(conn)
        if not rec:
            print("All records reviewed.")
            break
        print(format_record_card(rec, ev))
        choice = input("Decision [APPROVED / REJECTED / ESCALATED / QUIT]: ").strip().upper()
        if choice == "QUIT":
            break
        if choice not in VALID_DECISIONS:
            print("Invalid choice; record left PENDING.")
            continue
        notes = input("Enter required review notes: ").strip()
        if not notes:
            print("Review notes are required; record left PENDING.")
            continue
        res = record_decision(conn, rec["unique_id"], choice, reviewer_id=reviewer_id, notes=notes, is_group_action=False)
        print("Recorded:", res)
    print("Progress:", progress_summary(conn))
    conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Run isolated non-production test-record demonstration")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = ap.parse_args()
    if args.demo:
        res = run_non_production_demo()
        out_path = ROOT / "docs" / "results" / "phase16_review_queue" / "phase17_demo_output.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(res["card_preview"])
        print(json.dumps({k: v for k, v in res.items() if k != "card_preview"}, indent=2))
    else:
        interactive_loop(args.db)


if __name__ == "__main__":
    main()
