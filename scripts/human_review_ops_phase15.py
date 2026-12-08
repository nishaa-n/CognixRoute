#!/usr/bin/env python3
"""Phase 15: SQLite-backed Human Review Operations Ledger & Workbook Sync.

Supports:
- States: PENDING, IN_REVIEW,APPROVED, REJECTED, ESCALATED
- Individual record inspection & Phase 9/11 evidence visibility
- Mandatory individual expert review for all 50 Tier 2 high_risk records
- Reviewer identity, UTC timestamps, notes, and immutable append-only audit log
- Duplicate prevention & progress tracking
- Zero automatic approvals
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUAR_CSV = ROOT / "docs" / "results" / "phase11_model_comparison" / "reconciled_quarantined_pending_3606.csv"
DEFAULT_DB = ROOT / "data" / "human_review_ops.db"
OUT_DIR = ROOT / "docs" / "results" / "phase15_readiness"

VALID_STATES = {"PENDING", "IN_REVIEW", "APPROVED", "REJECTED", "ESCALATED"}


def init_review_db(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS review_records (
            unique_id TEXT PRIMARY KEY,
            review_tier TEXT NOT NULL,
            leakage_group TEXT NOT NULL,
            split TEXT NOT NULL,
            question TEXT NOT NULL,
            intent_category TEXT NOT NULL,
            complexity_level TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            expected_execution_pathway TEXT NOT NULL,
            mandatory_individual_review INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'PENDING',
            reviewer_id TEXT,
            reviewer_notes TEXT DEFAULT '',
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS review_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unique_id TEXT NOT NULL,
            prev_status TEXT,
            new_status TEXT NOT NULL,
            reviewer_id TEXT NOT NULL,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def sync_pending_records(conn: sqlite3.Connection, csv_path: Path = QUAR_CSV) -> dict:
    inserted = 0
    skipped = 0
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mandatory = 1 if (r.get("review_tier") == "Tier_2" and r.get("risk_level") == "high") else 0
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO review_records(
                    unique_id, review_tier, leakage_group, split, question,
                    intent_category, complexity_level, risk_level,
                    expected_execution_pathway, mandatory_individual_review, status
                ) VALUES (?,?,?,?,?,?,?,?,?,?, 'PENDING')
                """,
                (
                    r["unique_id"], r["review_tier"], r["leakage_group"], r["split"], r["question"],
                    r["intent_category"], r["complexity_level"], r["risk_level"],
                    r["expected_execution_pathway"], mandatory,
                ),
            )
            if cur.rowcount:
                inserted += 1
            else:
                skipped += 1
    conn.commit()
    return {"inserted": inserted, "duplicates_prevented": skipped}


def record_decision(
    conn: sqlite3.Connection,
    unique_id: str,
    new_status: str,
    reviewer_id: str,
    notes: str = "",
    is_group_action: bool = False,
) -> dict:
    if new_status not in VALID_STATES:
        raise ValueError(f"Invalid review state: {new_status}")
    if not reviewer_id or not reviewer_id.strip():
        raise ValueError("Reviewer identity is required")
    row = conn.execute("SELECT * FROM review_records WHERE unique_id=?", (unique_id,)).fetchone()
    if not row:
        raise KeyError(f"Unknown review record: {unique_id}")
    if is_group_action and row["mandatory_individual_review"] == 1:
        raise PermissionError("Mandatory individual expert review required for Tier 2 high_risk records")

    now = datetime.now(timezone.utc).isoformat()
    prev = row["status"]
    conn.execute(
        "UPDATE review_records SET status=?, reviewer_id=?, reviewer_notes=?, updated_at=? WHERE unique_id=?",
        (new_status, reviewer_id.strip(), notes, now, unique_id),
    )
    conn.execute(
        "INSERT INTO review_audit_log(unique_id, prev_status, new_status, reviewer_id, notes, created_at) VALUES (?,?,?,?,?,?)",
        (unique_id, prev, new_status, reviewer_id.strip(), notes, now),
    )
    conn.commit()
    return {"unique_id": unique_id, "prev_status": prev, "new_status": new_status, "reviewer_id": reviewer_id, "updated_at": now}


def progress_summary(conn: sqlite3.Connection) -> dict:
    counts = {r["status"]: r["c"] for r in conn.execute("SELECT status, COUNT(*) c FROM review_records GROUP BY status")}
    hr_pending = conn.execute(
        "SELECT COUNT(*) FROM review_records WHERE mandatory_individual_review=1 AND status!='APPROVED'"
    ).fetchone()[0]
    total = sum(counts.values())
    return {
        "total_records": total,
        "by_status": counts,
        "mandatory_high_risk_pending": hr_pending,
        "audit_log_entries": conn.execute("SELECT COUNT(*) FROM review_audit_log").fetchone()[0],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = init_review_db()
    sync_res = sync_pending_records(conn)
    prog = progress_summary(conn)
    out = {"sync": sync_res, "progress": prog, "automatic_approvals": 0}
    (OUT_DIR / "human_review_ops_status.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
