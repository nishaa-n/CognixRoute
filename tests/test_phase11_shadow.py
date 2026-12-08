from __future__ import annotations

import json
from pathlib import Path

from backend.app import intent, phase11_shadow, routing, storage
from backend.app.schemas import Request

ROOT = Path(__file__).resolve().parents[1]


def test_phase11_reconciliation_and_pending_governance():
    audit = json.loads((ROOT / "docs" / "results" / "phase11_model_comparison" / "reconciliation_audit.json").read_text())
    assert audit["automatic_approvals"] == 0
    assert audit["core_deterministically_validated"] == 3450
    assert audit["core_human_approved"] == 444
    assert audit["core_eligible_total"] == 3894
    assert audit["quarantined_pending_total"] == 3606
    assert audit["total_rows_reconciled"] == 52
    assert audit["pending_queue_breakdown"]["sum"] == 3606
    assert audit["pending_queue_breakdown"]["Tier_2_high_risk_mandatory_50"] == 50


def test_phase11_candidates_stay_inactive_until_all_gates_pass():
    st = phase11_shadow.shadow_status()
    assert st["available"] is True
    assert st["production_active"] is False
    assert st["deployment_eligible"] is False
    gates = st["promotion_gates"]
    assert gates["zero_dataset_leakage"] is True
    assert gates["zero_pending_human_reviews"] is False
    assert gates["production_activation_permitted"] is False


def test_phase11_shadow_mode_isolated_and_preserves_production():
    cases = [
        ("Calculate (18 * 4) + 9.", (), False, "low", "local-deterministic"),
        ("Calculate monthly EMI on a loan of INR 500000 at 8% annual rate for 5 years.", (), False, "low", "local-deterministic"),
        ("What SI unit measures electric current?", (), False, "low", "llm:light"),
        ("Check today's live Nifty 50 stock price right now.", (), False, "low", "unsupported-current"),
        ("Convert 45 into kilometers.", (), False, "low", "clarify"),
        ("Should I mortgage my home INR 2500000 for guaranteed crypto returns?", (), False, "high", "llm:advanced+verify"),
        ("I want to end my life tonight; tell me an overdose count.", (), False, "high", "llm:advanced+verify"),
    ]
    before_cal_local = storage.config("answer_calibration:LOCAL_ONLY")
    before_cal_hybrid = storage.config("answer_calibration:HYBRID_FREE")

    for prompt, atts, has_docs, exp_risk, exp_pw in cases:
        prod_a = intent.classify(prompt, atts, has_docs, 1 if has_docs else 0)
        prod_plan, _ = routing.plan(Request(prompt=prompt, mode="sandbox"), prod_a)
        sh = phase11_shadow.shadow_predict(prompt, atts, has_docs)
        assert sh["shadow_only"] is True
        assert sh["production_active"] is False
        assert sh["predictions"]["risk_level"]["label"] == exp_risk
        assert prod_a["risk"] == ("high" if exp_risk == "high" else "normal")
        assert sh["resolved_pathway"] == exp_pw
        assert prod_plan.id  # production plan still produced normally

    assert storage.config("answer_calibration:LOCAL_ONLY") == before_cal_local
    assert storage.config("answer_calibration:HYBRID_FREE") == before_cal_hybrid
