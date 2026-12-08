"""Train and independently evaluate 9-feature runtime answer_calibration.py calibration.

Fits strictly on train split, tunes on validation (preserving untouched test split), checks ECE < 0.05
and Brier < prior Brier, and activates ONLY if all deployment eligibility gates pass.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app import answer_calibration, storage


def ece_10_bins(y, p):
    total = len(y)
    if not total:
        return None
    ece = 0.0
    bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (p >= lo) & ((p < hi) if i < 9 else (p <= hi))
        if mask.any():
            acc = float(y[mask].mean())
            conf = float(p[mask].mean())
            gap = abs(acc - conf)
            ece += float(mask.mean()) * gap
            bins.append({"low": round(float(lo), 1), "high": round(float(hi), 1), "count": int(mask.sum()), "accuracy": round(acc, 4), "confidence": round(conf, 4)})
    return float(ece), bins


def evaluate_probs(y, p):
    ece, bins = ece_10_bins(y, p)
    return {
        "samples": int(len(y)),
        "positive": int((y == 1).sum()),
        "negative": int((y == 0).sum()),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "nll": round(float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])), 5),
        "ece_10_bins": round(ece, 5),
        "reliability_bins": bins,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider-mode", default="HYBRID_FREE", choices=("HYBRID_FREE", "LOCAL_ONLY"))
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration")
    p.add_argument("--activate", action="store_true", help="Activate runtime config if and only if all eligibility gates pass.")
    args = p.parse_args()

    src = args.input or (args.output / f"graph_observations_{args.provider_mode.lower()}.jsonl")
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]

    # Strictly keep observations matching answer_calibration.NAMES and filter out exact deterministic proofs
    # (deterministic proofs bypass statistical calibration at score=1.0; runtime calibration applies to non-proof traces).
    non_proof_groups = sorted({r["intent_group"] for r in rows if r.get("intent_group") and r["intent_group"] != "unknown"})
    splits = {s: [r for r in rows if r["split"] == s and r.get("confidence_features") and len(r["confidence_features"]) == len(answer_calibration.NAMES)] for s in ("train", "validation", "test")}

    # Ensure disjoint case_ids across splits (zero group leakage)
    ids = {s: {r["case_id"] for r in rr} for s, rr in splits.items()}
    assert not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]), "Case ID leakage detected across splits"

    X = {s: np.asarray([r["confidence_features"] for r in rr], dtype=float) for s, rr in splits.items()}
    y = {s: np.asarray([int(r["correct"]) for r in rr], dtype=int) for s, rr in splits.items()}

    gates = {
        "min_train_50": len(splits["train"]) >= 50,
        "min_val_15": len(splits["validation"]) >= 15,
        "min_test_15": len(splits["test"]) >= 15,
        "both_classes_train": len(set(y["train"].tolist())) == 2,
        "both_classes_val": len(set(y["validation"].tolist())) == 2,
        "both_classes_test": len(set(y["test"].tolist())) == 2,
    }

    report = {
        "provider_mode": args.provider_mode,
        "feature_names": list(answer_calibration.NAMES),
        "dataset_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "split_counts": {s: len(rr) for s, rr in splits.items()},
        "outcome_breakdown": {
            s: {
                "correct": int((y[s] == 1).sum()),
                "incorrect_or_failed": int((y[s] == 0).sum()),
                "uncertain_status": sum(r.get("status") in ("uncertain", "needs_clarification", "incomplete") for r in rr),
                "failed_status": sum(r.get("status") in ("failed", "stopped", "timeout", "no_feasible_route") for r in rr),
            }
            for s, rr in splits.items()
        },
        "gates": gates,
        "active": False,
        "status": "blocked_insufficient_data",
    }

    if all(gates.values()):
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        trials = []
        best = None
        cv = StratifiedKFold(n_splits=min(5, int(min((y["train"] == 1).sum(), (y["train"] == 0).sum()))), shuffle=True, random_state=42)
        for C in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            clf = LogisticRegression(C=C, max_iter=3000)
            oof_p = cross_val_predict(clf, X["train"], y["train"], cv=cv, method="predict_proba")[:, 1]
            clf.fit(X["train"], y["train"])
            cv_m = evaluate_probs(y["train"], oof_p)
            pv = clf.predict_proba(X["validation"])[:, 1]
            val_m = evaluate_probs(y["validation"], pv)
            trials.append({"C": C, "cv_brier": cv_m["brier"], "cv_ece": cv_m["ece_10_bins"], "val_brier": val_m["brier"], "val_nll": val_m["nll"], "val_ece": val_m["ece_10_bins"]})
            score_key = (-cv_m["brier"], -cv_m["ece_10_bins"])
            if best is None or score_key > best[0]:
                best = (score_key, C, clf)

        _, best_c, model = best
        # Optional 2-parameter Platt temperature scaling fit cleanly on validation logits (never touching test)
        z_val = (X["validation"] @ model.coef_[0] + model.intercept_[0]).reshape(-1, 1)
        platt = LogisticRegression(C=10.0, max_iter=2000).fit(z_val, y["validation"])
        raw_val_m = evaluate_probs(y["validation"], model.predict_proba(X["validation"])[:, 1])
        cal_val_m = evaluate_probs(y["validation"], platt.predict_proba(z_val)[:, 1])
        if cal_val_m["brier"] <= raw_val_m["brier"] and cal_val_m["ece_10_bins"] <= raw_val_m["ece_10_bins"]:
            a_scale = float(platt.coef_[0][0])
            b_shift = float(platt.intercept_[0])
            final_coef = (a_scale * model.coef_[0]).tolist()
            final_intercept = a_scale * float(model.intercept_[0]) + b_shift
            platt_applied = True
        else:
            final_coef = [float(c) for c in model.coef_[0].tolist()]
            final_intercept = float(model.intercept_[0])
            platt_applied = False

        def predict_prob(X_arr):
            z = np.clip(X_arr @ np.asarray(final_coef, dtype=float) + final_intercept, -40.0, 40.0)
            return 1.0 / (1.0 + np.exp(-z))

        prior_p = float(y["train"].mean())
        val_prior_brier = round(float(brier_score_loss(y["validation"], np.full(len(y["validation"]), prior_p))), 5)
        test_prior_brier = round(float(brier_score_loss(y["test"], np.full(len(y["test"]), prior_p))), 5)

        val_metrics = evaluate_probs(y["validation"], predict_prob(X["validation"]))
        test_metrics = evaluate_probs(y["test"], predict_prob(X["test"]))

        gates["val_beats_prior_brier"] = val_metrics["brier"] < val_prior_brier
        gates["test_beats_prior_brier"] = test_metrics["brier"] < test_prior_brier
        gates["val_ece_below_0_05"] = val_metrics["ece_10_bins"] < 0.05
        gates["test_ece_below_0_05"] = test_metrics["ece_10_bins"] < 0.05

        eligible = all(gates.values())
        artifact = {
            "status": "active" if eligible else "rejected_calibration_gate_failed",
            "provider_mode": args.provider_mode,
            "feature_names": list(answer_calibration.NAMES),
            "coef": final_coef,
            "intercept": final_intercept,
            "selected_C": best_c,
            "platt_recalibrated_on_validation": platt_applied,
            "supported_intent_groups": non_proof_groups,
            "feature_min": [float(v) for v in X["train"].min(axis=0).tolist()],
            "feature_max": [float(v) for v in X["train"].max(axis=0).tolist()],
            "dataset_sha256": report["dataset_sha256"],
            "training_samples": len(y["train"]),
            "validation_samples": len(y["validation"]),
            "test_samples": len(y["test"]),
            "validation": val_metrics,
            "test": test_metrics,
            "validation_base_rate_brier": val_prior_brier,
            "test_base_rate_brier": test_prior_brier,
            "trained": time.time(),
            "method": "Regularized logistic regression over 9 runtime answer_calibration features (group-disjoint splits)",
        }

        report.update({
            "selected_C": best_c,
            "trials": trials,
            "validation": val_metrics,
            "test": test_metrics,
            "validation_base_rate_brier": val_prior_brier,
            "test_base_rate_brier": test_prior_brier,
            "gates": gates,
            "deployment_eligible": eligible,
            "status": artifact["status"],
            "active": bool(eligible and args.activate),
            "artifact": artifact,
        })

        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"answer_calibration_candidate_{args.provider_mode.lower()}.json").write_text(json.dumps(artifact, indent=2) + "\n")
        if eligible and args.activate:
            storage.init()
            storage.set_config(f"answer_calibration:{args.provider_mode}", artifact)
            art_file = ROOT / "backend/app/artifacts" / (f"answer_calibration_{args.provider_mode.lower()}.json")
            art_file.write_text(json.dumps(artifact, indent=2) + "\n")

    (args.output / f"graph_calibration_report_{args.provider_mode.lower()}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "artifact"}, indent=2))


if __name__ == "__main__":
    main()
