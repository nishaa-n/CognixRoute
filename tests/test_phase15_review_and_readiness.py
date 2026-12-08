from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from backend.app import answer_calibration, phase11_shadow, routing, storage
from backend.app.schemas import Request
from scripts.human_review_ops_phase15 import (
    init_review_db,
    progress_summary,
    record_decision,
    sync_pending_records,
)

ROOT = Path(__file__).resolve().parents[1]


def test_human_review_ops_workflow_and_high_risk_guard(tmp_path: Path):
    conn = init_review_db(tmp_path / "review_test.db")
    sync1 = sync_pending_records(conn)
    sync2 = sync_pending_records(conn)
    assert sync1["inserted"] == 3606
    assert sync2["duplicates_prevented"] == 3606

    prog = progress_summary(conn)
    assert prog["total_records"] == 3606
    assert prog["by_status"]["PENDING"] == 3606
    assert prog["mandatory_high_risk_pending"] == 50

    hr_row = conn.execute("SELECT unique_id FROM review_records WHERE mandatory_individual_review=1 LIMIT 1").fetchone()
    with pytest.raises(PermissionError):
        record_decision(conn, hr_row["unique_id"], "APPROVED", "reviewer-1", is_group_action=True)

    res = record_decision(conn, hr_row["unique_id"], "ESCALATED", "expert-1", notes="Needs clinical check", is_group_action=False)
    assert res["new_status"] == "ESCALATED"
    assert progress_summary(conn)["audit_log_entries"] == 1


def test_phase15_production_gates_and_calibrators_preserved():
    st = phase11_shadow.shadow_status()
    assert st["production_active"] is False
    assert st["deployment_eligible"] is False

    for mod in ("vision", "audio"):
        p = ROOT / "backend" / "app" / "artifacts" / f"answer_calibration_{mod}_hybrid_free.json"
        d = json.loads(p.read_text())
        assert d["status"] == "active"
        assert d["test_metrics"]["ece"] < 0.05

    with storage.db() as c:
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
