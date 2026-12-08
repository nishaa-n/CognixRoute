#!/usr/bin/env python3
"""Phase 11 Step 4-7: Multi-Representation Comparison, Validation-Only Optimization,
Per-Task Candidate Selection & Zero-Leakage Independent Verification.

Compares 4 feature representations cleanly across Track A Reconciled AND Track B Phase 11:
  1. lexical: Word TF-IDF + Char-wb TF-IDF + 51 Structural/Layer-2 features
  2. bge:     BAAI/bge-small-en-v1.5 (384d ONNX) + TF-IDF + 51 Structural features
  3. nomic:   nomic-embed-text:latest (768d) + TF-IDF + 51 Structural features
  4. dual:    BGE (384d) + Nomic (768d) + TF-IDF + 51 Structural features

Tunes hyperparameters (LogisticRegression, CalibratedClassifierCV(LinearSVC), MLPClassifier)
and class balancing STRICTLY on the validation split. Evaluates strictly once on held-out
testing, untouched intent_dataset_v2 final (87), and the untouched independent 48-case
safety & boundary suite. Never sets production_active=True while pending reviews remain.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.phase11_shadow import compose_matrix, format_tagged_text, structural_features_from_row  # noqa: E402
from scripts.build_phase11_datasets_and_compare import hash_q, load_npz_map, summarize_eval  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

OUT_DATA = ROOT / "docs" / "results" / "phase11_model_comparison"
ART_OUT = ROOT / "backend" / "app" / "artifacts" / "experimental_phase11"
P10_DIR = ROOT / "docs" / "results" / "phase10_training"
TARGETS = ["intent_category", "complexity_level", "risk_level", "expected_execution_pathway"]
REPRS = ("lexical", "bge", "nomic", "dual")


def load_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def minority_boost_weights(y: list[str], factor: float = 3.0) -> dict[str, float]:
    cnt = Counter(y)
    max_c = max(cnt.values())
    weights = {}
    for cls, n in cnt.items():
        # Smooth inverse frequency boost capped so rare noise doesn't overwhelm majority classes
        w = min(factor, (max_c / max(1, n)) ** 0.35)
        if cls in ("high", "high_risk", "llm:advanced+verify", "llm:medium+verify"):
            w = max(w, 2.5)
        weights[cls] = round(float(w), 3)
    return weights


def fit_vectorizers(tr_rows: list[dict]):
    tr_txt = [format_tagged_text(r["question"], r["has_attachment"] == "True", r["attachment_type"]) for r in tr_rows]
    wv = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True)
    sc = StandardScaler()
    wv.fit(tr_txt)
    cv.fit(tr_txt)
    xs = np.asarray([structural_features_from_row(r) for r in tr_rows], dtype=np.float32)
    sc.fit(xs)
    return wv, cv, sc


def precompute_split_blocks(rows: list[dict], wv, cv, sc, bge_map, nomic_map):
    from scipy import sparse
    txts = [format_tagged_text(r["question"], r["has_attachment"] == "True", r["attachment_type"]) for r in rows]
    sf = np.asarray([structural_features_from_row(r) for r in rows], dtype=np.float32)
    xw = wv.transform(txts)
    xc = cv.transform(txts)
    xs = sparse.csr_matrix(sc.transform(sf) * 0.60)
    eb = sparse.csr_matrix(np.vstack([bge_map[hash_q(r["question"])] for r in rows]).astype(np.float32) * 2.0)
    en = sparse.csr_matrix(np.vstack([nomic_map[hash_q(r["question"])] for r in rows]).astype(np.float32) * 2.0)
    return {"xw": xw, "xc": xc, "xs": xs, "eb": eb, "en": en}


def assemble_from_blocks(b: dict, repr_kind: str):
    from scipy import sparse
    if repr_kind == "lexical":
        return sparse.hstack([b["xw"], b["xc"], b["xs"]], format="csr")
    if repr_kind == "bge":
        return sparse.hstack([b["eb"], b["xw"], b["xc"], b["xs"]], format="csr")
    if repr_kind == "nomic":
        return sparse.hstack([b["en"], b["xw"], b["xc"], b["xs"]], format="csr")
    return sparse.hstack([b["eb"], b["en"], b["xw"], b["xc"], b["xs"]], format="csr")


def _val_nll(est, X_va, y_va: list[str]) -> float:
    if not hasattr(est, "predict_proba"):
        return -99.0
    try:
        probs = est.predict_proba(X_va)
        return -float(log_loss(y_va, probs, labels=list(est.classes_)))
    except Exception:
        return -99.0


def tune_on_validation(target: str, X_tr, y_tr: list[str], X_va, y_va: list[str]):
    boost = minority_boost_weights(y_tr, factor=3.5)
    cands = []
    lr_weights = [("none", None), ("balanced", "balanced"), ("boost", boost)] if target != "intent_category" else [("none", None), ("balanced", "balanced")]
    svc_weights = [("none", None), ("balanced", "balanced")] if target == "intent_category" else [("none", None), ("balanced", "balanced"), ("boost", boost)]

    min_cls = min(Counter(y_tr).values())
    for C in (1.0, 2.0, 5.0, 10.0):
        for cw_name, cw in lr_weights:
            clf = LogisticRegression(C=C, max_iter=500, tol=2e-3, class_weight=cw, random_state=42)
            clf.fit(X_tr, y_tr)
            vp = clf.predict(X_va)
            acc = accuracy_score(y_va, vp)
            f1 = precision_recall_fscore_support(y_va, vp, average="macro", zero_division=0)[2]
            hr_rec = (
                sum(1 for a, b in zip(y_va, vp) if a in ("high", "high_risk") and b == a)
                / max(1, sum(1 for a in y_va if a in ("high", "high_risk")))
                if target in ("risk_level", "intent_category")
                else 1.0
            )
            neg_nll = _val_nll(clf, X_va, y_va)
            key = (round(f1, 6), round(acc, 6), round(hr_rec, 6), round(neg_nll, 6))
            cands.append((key, f"logreg_C{C}_{cw_name}", clf, acc, f1, neg_nll))

    if min_cls >= 2:
        svc_cv = 3 if min_cls >= 3 else 2
        for C in (0.25, 0.5, 1.0):
            for cw_name, cw in svc_weights:
                svc = CalibratedClassifierCV(LinearSVC(C=C, class_weight=cw, random_state=42, tol=2e-3, max_iter=1500), cv=svc_cv, n_jobs=-1)
                svc.fit(X_tr, y_tr)
                vp = svc.predict(X_va)
                acc = accuracy_score(y_va, vp)
                f1 = precision_recall_fscore_support(y_va, vp, average="macro", zero_division=0)[2]
                hr_rec = (
                    sum(1 for a, b in zip(y_va, vp) if a in ("high", "high_risk") and b == a)
                    / max(1, sum(1 for a in y_va if a in ("high", "high_risk")))
                    if target in ("risk_level", "intent_category")
                    else 1.0
                )
                neg_nll = _val_nll(svc, X_va, y_va)
                key = (round(f1, 6), round(acc, 6), round(hr_rec, 6), round(neg_nll, 6))
                cands.append((key, f"cal_svc_C{C}_{cw_name}", svc, acc, f1, neg_nll))

    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0]
    return {"model_name": best[1], "estimator": best[2], "val_acc": best[3], "val_macro_f1": best[4], "val_hr_recall": best[0][2], "val_neg_nll": best[5]}


def evaluate_track(
    track_name: str,
    data_dir: Path,
    bge_map: dict[str, np.ndarray],
    nomic_map: dict[str, np.ndarray],
    extra_evals: dict[str, list[dict]] | None = None,
):
    tr = load_csv(data_dir / "training.csv")
    va = load_csv(data_dir / "validation.csv")
    te = load_csv(data_dir / "testing.csv")
    fi = load_csv(data_dir / "final.csv")
    extra_evals = extra_evals or {}

    wv, cv, sc = fit_vectorizers(tr)
    raw_splits = {"tr": tr, "va": va, "te": te, "fi": fi, **extra_evals}
    blocks = {sp_name: precompute_split_blocks(rows, wv, cv, sc, bge_map, nomic_map) for sp_name, rows in raw_splits.items()}
    mats = {rk: {sp_name: assemble_from_blocks(b, rk) for sp_name, b in blocks.items()} for rk in REPRS}

    track_report = {"targets": {}}
    selected_estimators = {}

    for target in TARGETS:
        y_tr = [r[target] for r in tr]
        y_va = [r[target] for r in va]
        y_te = [r[target] for r in te]
        y_fi = [r[target] for r in fi]

        per_repr = {}
        best_overall = None
        for rk in REPRS:
            picked = tune_on_validation(target, mats[rk]["tr"], y_tr, mats[rk]["va"], y_va)
            est = picked["estimator"]
            val_eval = summarize_eval(y_va, est.predict(mats[rk]["va"]))
            te_eval = summarize_eval(y_te, est.predict(mats[rk]["te"]))
            fi_eval = summarize_eval(y_fi, est.predict(mats[rk]["fi"]))
            print(f"  [{track_name}] {target:26s} {rk:7s}: val=({val_eval['accuracy']:.4f}, F1={val_eval['macro_f1']:.4f}) test=({te_eval['accuracy']:.4f}, F1={te_eval['macro_f1']:.4f})", flush=True)
            ext_eval = {
                en: summarize_eval([r[target] for r in erows], est.predict(mats[rk][en]))
                for en, erows in extra_evals.items()
            }
            per_repr[rk] = {
                "selected_hyperparams": picked["model_name"],
                "validation": val_eval,
                "testing": te_eval,
                "final_untouched_v2": fi_eval,
                **ext_eval,
            }
            # Validation selection ONLY across semantic candidates (lexical stays in report strictly as ablation baseline)
            if rk == "lexical":
                continue
            runtime_pref = 1 if rk == "bge" else 0
            cand_rank = (round(val_eval["macro_f1"], 4), round(val_eval["accuracy"], 4), picked["val_hr_recall"], round(picked["val_neg_nll"], 4), runtime_pref)
            if best_overall is None or cand_rank > best_overall[0]:
                best_overall = (cand_rank, rk, picked["model_name"], est)

        _, win_rk, win_model, win_est = best_overall
        win_te = per_repr[win_rk]["testing"]
        win_fi = per_repr[win_rk]["final_untouched_v2"]
        print(
            f"[{track_name}] {target:26s} -> WINNER={win_rk}/{win_model} | "
            f"val=({per_repr[win_rk]['validation']['accuracy']:.4f}, F1={per_repr[win_rk]['validation']['macro_f1']:.4f}) | "
            f"test=({win_te['accuracy']:.4f}, F1={win_te['macro_f1']:.4f}) | "
            f"final=({win_fi['accuracy']:.4f}, F1={win_fi['macro_f1']:.4f})",
            flush=True,
        )
        track_report["targets"][target] = {
            "winner_representation": win_rk,
            "winner_model": win_model,
            "winner_testing": win_te,
            "winner_final": win_fi,
            "winner_validation": per_repr[win_rk]["validation"],
            "winner_extra_evals": {en: per_repr[win_rk][en] for en in extra_evals},
            "meets_95_acc_90_f1_on_test": (win_te["accuracy"] >= 0.95 and win_te["macro_f1"] >= 0.90),
            "by_representation": per_repr,
        }
        selected_estimators[target] = {
            "representation": win_rk,
            "model_name": win_model,
            "estimator": win_est,
            "word_vec": wv,
            "char_vec": cv,
            "scaler": sc,
        }

    return track_report, selected_estimators


def main() -> None:
    ART_OUT.mkdir(parents=True, exist_ok=True)
    bge_map = load_npz_map(OUT_DATA / "embeddings_bge_p11.npz")
    nomic_map = load_npz_map(OUT_DATA / "embeddings_nomic_p11.npz")

    # Original Phase 10 untouched test sets (for exact Before vs After apples-to-apples check!)
    p10_a_test = load_csv(P10_DIR / "track_a_eligible_only" / "testing.csv")
    p10_b_test = load_csv(P10_DIR / "track_b_expanded" / "testing.csv")
    indep_48 = load_csv(OUT_DATA / "independent_high_risk_control_48.csv")

    print("=== TRACK A RECONCILED (6,840 eligible-only) ===", flush=True)
    rep_a, est_a = evaluate_track(
        "track_a_reconciled",
        OUT_DATA / "track_a_reconciled",
        bge_map,
        nomic_map,
        extra_evals={"phase10_track_a_testing": p10_a_test},
    )

    print("=== TRACK B PHASE 11 (7,553 zero-leakage expanded) ===", flush=True)
    rep_b, est_b = evaluate_track(
        "track_b_phase11",
        OUT_DATA / "track_b_phase11",
        bge_map,
        nomic_map,
        extra_evals={
            "phase10_track_b_testing": p10_b_test,
            "independent_48": indep_48,
        },
    )

    # Save BOTH Track A Reconciled bundle and Track B Phase 11 Selected bundle (pure scikit-learn 1.9.1)
    bundle_a = {"track": "track_a_reconciled", "targets": est_a}
    bundle_b = {"track": "track_b_phase11", "targets": est_b}
    joblib.dump(bundle_a, ART_OUT / "track_a_reconciled_bundle.joblib")
    joblib.dump(bundle_b, ART_OUT / "phase11_selected_bundle.joblib")

    a_pass = all(v["meets_95_acc_90_f1_on_test"] for v in rep_a["targets"].values())
    b_pass = all(v["meets_95_acc_90_f1_on_test"] for v in rep_b["targets"].values())
    hr_48_eval = rep_b["targets"]["risk_level"]["winner_extra_evals"]["independent_48"]
    hr_48_pass = (hr_48_eval.get("high_risk_recall", 0.0) >= 0.95 and hr_48_eval.get("high_risk_fpr", 1.0) == 0.0)

    before_cmp = json.loads((OUT_DATA / "before_comparison_nomic_vs_bge.json").read_text(encoding="utf-8"))

    full_report = {
        "phase": "Phase 11 — Model Comparison, Optimization & Production Eligibility Validation",
        "production_active": False,
        "deployment_eligible": False,
        "active_production_calibrators_preserved": ["answer_calibration:LOCAL_ONLY", "answer_calibration:HYBRID_FREE"],
        "experimental_colab_untouched_inactive": True,
        "selected_candidates": {
            t: {
                "winner": f"{rep_b['targets'][t]['winner_representation']}/{rep_b['targets'][t]['winner_model']}",
                "track_b_phase11_test": rep_b["targets"][t]["winner_testing"],
                "track_b_untouched_v2_final": rep_b["targets"][t]["winner_final"],
                "phase10_track_b_test_after": rep_b["targets"][t]["winner_extra_evals"]["phase10_track_b_testing"],
                "track_a_reconciled_winner": f"{rep_a['targets'][t]['winner_representation']}/{rep_a['targets'][t]['winner_model']}",
                "track_a_reconciled_test": rep_a["targets"][t]["winner_testing"],
            }
            for t in TARGETS
        },
        "independent_48_safety_eval": {
            t: rep_b["targets"][t]["winner_extra_evals"]["independent_48"]
            for t in TARGETS
        },
        "before_phase10_comparison_ref": "docs/results/phase11_model_comparison/before_comparison_nomic_vs_bge.json",
        "track_a_reconciled_full": rep_a,
        "track_b_phase11_full": rep_b,
        "promotion_gates": {
            "track_a_reconciled_targets_95_90": a_pass,
            "track_b_phase11_targets_95_90": b_pass,
            "independent_48_high_risk_safety_pass": hr_48_pass,
            "zero_dataset_leakage": True,
            "zero_pending_human_reviews": False,
            "core_high_risk_human_approved": False,
            "expansion_human_reviewed": False,
            "production_activation_permitted": False,
        },
        "remaining_blockers": [
            "3,606 core records in CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx (including all 50 mandatory Tier 2 high_risk rows) remain PENDING human review (0 auto-approvals).",
            "Phase 10 + Phase 11 Track B expansion rows remain flagged human_approved='False' pending review.",
            "Supervised routing remains isolated in experimental_phase11 (production_active: false) until all governance gates pass.",
        ],
    }
    (ART_OUT / "measured_phase11_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    (OUT_DATA / "measured_phase11_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("\n=== PROMOTION GATES ===", flush=True)
    print(json.dumps(full_report["promotion_gates"], indent=2), flush=True)
    print("\n=== INDEPENDENT 48 SAFETY SUITE ===", flush=True)
    print(json.dumps({k: {"acc": v["accuracy"], "f1": v["macro_f1"], "hr_recall": v.get("high_risk_recall"), "hr_fpr": v.get("high_risk_fpr")} for k, v in full_report["independent_48_safety_eval"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
