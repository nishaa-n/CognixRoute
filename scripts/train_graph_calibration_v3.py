"""Train & select 9-feature runtime answer_calibration.py calibration via out-of-fold validation ONLY, then evaluate ONCE on untouched fresh test.

Compares raw CV-tuned LogisticRegression, validation prior-odds intercept adjustment (evaluated out-of-fold),
and validation Platt scaling (evaluated out-of-fold) strictly on validation data. Never fits or selects on test data.
Activates answer_calibration:<provider_mode> only if all deployment gates pass (including ECE < 0.05 on both splits).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app import answer_calibration, storage


def ece_10_bins(y, p):
    total = len(y)
    if not total:
        return None, []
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
    p.add_argument("--input", type=Path, default=ROOT / "docs/results/graph_calibration_v4/graph_observations_hybrid_free.jsonl")
    p.add_argument("--extra-train", type=Path, nargs="*", default=[], help="Optional non-test prior rows used ONLY in train")
    p.add_argument("--extra-val", type=Path, nargs="*", default=[], help="Optional prior validation rows used ONLY in validation")
    p.add_argument("--exclude-extra-groups", nargs="*", default=[], help="Exclude prior pre-fix groups from extra splits")
    p.add_argument("--exclude-extra-status", nargs="*", default=[], help="Exclude prior pre-fix statuses from extra splits")
    p.add_argument("--output", type=Path, default=ROOT / "docs/results/graph_calibration_v4")
    p.add_argument("--activate", action="store_true")
    args = p.parse_args()

    rows = [json.loads(l) for l in args.input.read_text().splitlines() if l.strip()]
    splits = {
        s: [
            r
            for r in rows
            if r["split"] == s
            and r.get("intent_group") not in ("deterministic", "unknown", None)
            and r.get("verification_status") != "deterministically_verified"
            and r.get("confidence_features")
            and len(r["confidence_features"]) == len(answer_calibration.NAMES)
        ]
        for s in ("train", "validation", "test")
    }
    ids = {s: {r["case_id"] for r in rr} for s, rr in splits.items()}
    assert not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]), "Case ID leakage across splits"

    ex_grp = {"deterministic", "unknown", None, *args.exclude_extra_groups}
    ex_st = set(args.exclude_extra_status)
    for ep in args.extra_train:
        extra_rows = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        # Strictly exclude any test split or deterministic/pre-fix rows from extra_train
        splits["train"].extend(
            r for r in extra_rows
            if r["split"] == "train"
            and r.get("intent_group") not in ex_grp
            and r.get("status") not in ex_st
            and r.get("verification_status") != "deterministically_verified"
            and r.get("confidence_features")
            and len(r["confidence_features"]) == len(answer_calibration.NAMES)
        )
    for ep in args.extra_val:
        extra_rows = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        splits["validation"].extend(
            r for r in extra_rows
            if r["split"] == "validation"
            and r.get("intent_group") not in ex_grp
            and r.get("status") not in ex_st
            and r.get("verification_status") != "deterministically_verified"
            and r.get("confidence_features")
            and len(r["confidence_features"]) == len(answer_calibration.NAMES)
        )

    supported_groups = sorted({r["intent_group"] for rr in splits.values() for r in rr if r.get("intent_group") and r["intent_group"] not in ("unknown", "deterministic")})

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
        "dataset_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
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
        val_cv_n = min(5, int(min((y["validation"] == 1).sum(), (y["validation"] == 0).sum())))
        val_cv = StratifiedKFold(n_splits=max(2, val_cv_n), shuffle=True, random_state=42)

        candidates = []
        for C in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
            clf = LogisticRegression(C=C, max_iter=3000).fit(X["train"], y["train"])
            w0 = clf.coef_[0].copy()
            b0 = float(clf.intercept_[0])
            z_val = X["validation"] @ w0 + b0
            p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_val, -40.0, 40.0)))
            m_raw = evaluate_probs(y["validation"], p_raw)
            candidates.append({
                "name": f"logreg_C{C}_raw",
                "val_oof_metrics": m_raw,
                "coef": w0.tolist(),
                "intercept": b0,
            })

            # Out-of-fold Platt scaling inside validation (unbiased ECE/Brier model selection)
            if val_cv_n >= 2:
                oof_platt = cross_val_predict(
                    LogisticRegression(C=5.0, max_iter=2000), z_val.reshape(-1, 1), y["validation"], cv=val_cv, method="predict_proba"
                )[:, 1]
                m_oof_platt = evaluate_probs(y["validation"], oof_platt)
                platt_full = LogisticRegression(C=5.0, max_iter=2000).fit(z_val.reshape(-1, 1), y["validation"])
                a_sc = float(platt_full.coef_[0][0])
                b_sc = float(platt_full.intercept_[0])
                if a_sc > 0:
                    candidates.append({
                        "name": f"logreg_C{C}_platt",
                        "val_oof_metrics": m_oof_platt,
                        "coef": (a_sc * w0).tolist(),
                        "intercept": a_sc * b0 + b_sc,
                    })

                # Out-of-fold bounded Isotonic calibration inside validation (unbiased selection)
                oof_iso = np.zeros(len(y["validation"]), dtype=float)
                for i_tr, i_va in val_cv.split(X["validation"], y["validation"]):
                    iso_cv = IsotonicRegression(y_min=0.02, y_max=0.95, out_of_bounds="clip").fit(p_raw[i_tr], y["validation"][i_tr])
                    oof_iso[i_va] = iso_cv.predict(p_raw[i_va])
                m_oof_iso = evaluate_probs(y["validation"], oof_iso)
                iso_full = IsotonicRegression(y_min=0.02, y_max=0.95, out_of_bounds="clip").fit(p_raw, y["validation"])
                candidates.append({
                    "name": f"logreg_C{C}_isotonic",
                    "val_oof_metrics": m_oof_iso,
                    "coef": w0.tolist(),
                    "intercept": b0,
                    "isotonic_x": [float(v) for v in iso_full.X_thresholds_],
                    "isotonic_y": [float(v) for v in iso_full.y_thresholds_],
                })

        # Select calibration method strictly by unbiased out-of-fold validation performance
        winner = min(
            candidates,
            key=lambda c: (
                0 if c["val_oof_metrics"]["ece_10_bins"] < 0.05 else 1,
                c["val_oof_metrics"]["ece_10_bins"] + c["val_oof_metrics"]["brier"],
            ),
        )

        final_coef = [float(v) for v in winner["coef"]]
        final_intercept = float(winner["intercept"])

        def pred(X_arr):
            z = np.clip(X_arr @ np.asarray(final_coef, dtype=float) + final_intercept, -40.0, 40.0)
            p = 1.0 / (1.0 + np.exp(-z))
            if winner.get("isotonic_x") and winner.get("isotonic_y"):
                p = np.interp(p, winner["isotonic_x"], winner["isotonic_y"])
            return np.clip(p, 0.0, 1.0)

        prior_p = float(y["train"].mean())
        val_prior_brier = round(float(brier_score_loss(y["validation"], np.full(len(y["validation"]), prior_p))), 5)
        test_prior_brier = round(float(brier_score_loss(y["test"], np.full(len(y["test"]), prior_p))), 5)

        val_metrics = winner["val_oof_metrics"]
        test_metrics = evaluate_probs(y["test"], pred(X["test"]))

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
            **({"isotonic_x": winner["isotonic_x"], "isotonic_y": winner["isotonic_y"]} if winner.get("isotonic_x") else {}),
            "selected_method": winner["name"],
            "supported_intent_groups": supported_groups,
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
            "gates": dict(gates),
            "trained": time.time(),
            "method": f"{winner['name']} over 9 runtime features; selected via OOF validation only, evaluated once on fresh untouched test",
        }

        report.update({
            "selected_method": winner["name"],
            "candidates_evaluated_on_validation": len(candidates),
            "validation_oof": val_metrics,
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
            art_file = ROOT / "backend/app/artifacts" / f"answer_calibration_{args.provider_mode.lower()}.json"
            art_file.write_text(json.dumps(artifact, indent=2) + "\n")

    (args.output / f"graph_calibration_report_{args.provider_mode.lower()}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "artifact"}, indent=2))


if __name__ == "__main__":
    main()
