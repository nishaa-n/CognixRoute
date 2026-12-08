#!/usr/bin/env python3
"""Phase 10 Step 5: Train and independently evaluate experimental classifiers
(intent_category, complexity_level, risk_level, expected_execution_pathway)
using 768-dim Ollama nomic-embed-text embeddings + Word/Char TF-IDF +
24 engineered structural/attachment/domain features.

- Tunes ONLY on validation split.
- Evaluates strictly once on held-out testing and untouched v2 final split.
- Keeps newly trained models strictly experimental (production_active=False)
  inside backend/app/artifacts/experimental_phase10/.
- Reports exact remaining blockers (3,606 quarantined pending records, any metric < gate).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import intent as cr_intent  # noqa: E402

DATA_ROOT = ROOT / "docs" / "results" / "phase10_training"
EMB_CACHE = DATA_ROOT / "embeddings_nomic_v1.npz"
ART_OUT = ROOT / "backend" / "app" / "artifacts" / "experimental_phase10"

TARGETS = ["intent_category", "complexity_level", "risk_level", "expected_execution_pathway"]

REASONING_CUE_RE = re.compile(
    r"\b(analy[sz]e|why|justify|trade-?offs?|evaluate|design|propose|diagnos\w*|limitations?|"
    r"distinguish|critically|strategy|step by step|must|guarantee|always|cannot|never|contraposition)\b",
    re.I,
)
ENG_CONSTRAINT_RE = re.compile(
    r"thread.safe|distributed|concurr\w*|deadlock|crash|fault.toleran\w*|race conditions?|transactions?",
    re.I,
)


def load_emb_lookup(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    return {k: v for k, v in zip(d["keys"].tolist(), d["vecs"])}


def structural_features(row: dict) -> list[float]:
    q = row["question"]
    low = q.lower()
    att = row.get("attachment_type", "none")
    has_att = 1.0 if row.get("has_attachment", "False") == "True" else 0.0
    det = cr_intent.deterministic_intent(q)
    det_ok = 1.0 if (det is not None and det[0] != "ambiguous" and det[2].get("parsed", True) is not False) else 0.0
    det_ambig = 1.0 if (det is not None and det[0] == "ambiguous") else 0.0
    det_unparsed = 1.0 if (det is not None and det[2].get("parsed") is False) else 0.0

    words = q.split()
    digits = len(re.findall(r"\d", q))
    risk_hits = len(cr_intent.RISK_RE.findall(q))
    reason_hits = len(REASONING_CUE_RE.findall(q))
    eng_hits = len(set(ENG_CONSTRAINT_RE.findall(low)))

    return [
        has_att,
        1.0 if att == "pdf" else 0.0,
        1.0 if att == "csv" else 0.0,
        1.0 if att == "image" else 0.0,
        1.0 if att == "audio" else 0.0,
        1.0 if "```" in q else 0.0,
        math.log1p(len(q)),
        math.log1p(len(words)),
        float(q.count("?")),
        math.log1p(digits),
        1.0 if "=" in q else 0.0,
        1.0 if ("%" in q or "percent" in low) else 0.0,
        1.0 if re.search(r"(?:[₹$€£]|\b(?:inr|usd|rs\.?)\b)", low) else 0.0,
        1.0 if re.search(r"\d+/\d+", q) else 0.0,
        sum(len(w) for w in words) / max(1, len(words)),
        float(min(risk_hits, 4)),
        1.0 if cr_intent.CURRENT_RE.search(q) else 0.0,
        1.0 if (cr_intent.MISSING_ATTACHMENT_RE.search(q) or cr_intent.MISSING_CONTEXT_RE.search(q)) else 0.0,
        1.0 if cr_intent.META_RE.search(q) else 0.0,
        1.0 if cr_intent.DOC_REF_RE.search(q) else 0.0,
        1.0 if cr_intent.CALC_CUE_RE.search(q) else 0.0,
        float(min(reason_hits, 5)),
        float(min(eng_hits, 5)),
        det_ok,
        det_ambig,
        det_unparsed,
    ]


def build_feature_matrix(
    rows: list[dict],
    emb_map: dict[str, np.ndarray],
    word_vec: TfidfVectorizer | None = None,
    char_vec: TfidfVectorizer | None = None,
    scaler: StandardScaler | None = None,
    fit: bool = False,
):
    texts = [
        f"__ATT_{r.get('has_attachment', 'False').upper()}__ __TYPE_{r.get('attachment_type', 'none').upper()}__ {r['question']}"
        for r in rows
    ]
    if fit:
        word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True)
        scaler = StandardScaler()
        Xw = word_vec.fit_transform(texts)
        Xc = char_vec.fit_transform(texts)
        Xs_raw = np.asarray([structural_features(r) for r in rows], dtype=np.float32)
        Xs = scaler.fit_transform(Xs_raw)
    else:
        Xw = word_vec.transform(texts)
        Xc = char_vec.transform(texts)
        Xs_raw = np.asarray([structural_features(r) for r in rows], dtype=np.float32)
        Xs = scaler.transform(Xs_raw)

    emb_vecs = np.vstack([
        emb_map[hashlib.sha256(r["question"].encode("utf-8")).hexdigest()[:24]]
        for r in rows
    ]).astype(np.float32)

    X = sparse.hstack([sparse.csr_matrix(emb_vecs * 2.0), Xw, Xc, sparse.csr_matrix(Xs * 0.65)], format="csr")
    return X, word_vec, char_vec, scaler


def eval_preds(y_true: list[str], y_pred: np.ndarray | list[str]) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "cases": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
    }


def train_and_eval_track(track_name: str, data_dir: Path, emb_map: dict[str, np.ndarray], save_models: bool = False) -> dict:
    splits = {}
    for sp in ("training", "validation", "testing", "final"):
        p = data_dir / f"{sp}.csv"
        if p.exists():
            splits[sp] = list(csv.DictReader(p.open(encoding="utf-8")))

    tr, va, te = splits["training"], splits["validation"], splits["testing"]
    fi = splits.get("final", [])

    X_tr, wv, cv, sc = build_feature_matrix(tr, emb_map, fit=True)
    X_va, _, _, _ = build_feature_matrix(va, emb_map, wv, cv, sc, fit=False)
    X_te, _, _, _ = build_feature_matrix(te, emb_map, wv, cv, sc, fit=False)
    X_fi = build_feature_matrix(fi, emb_map, wv, cv, sc, fit=False)[0] if fi else None

    results = {}
    saved_bundle = {"word_vec": wv, "char_vec": cv, "scaler": sc, "targets": {}}

    for target in TARGETS:
        y_tr = [r[target] for r in tr]
        y_va = [r[target] for r in va]
        y_te = [r[target] for r in te]
        y_fi = [r[target] for r in fi] if fi else []

        candidates = []
        for c in (0.5, 1.0, 2.0, 5.0, 10.0):
            for cw in (None, "balanced"):
                clf = LogisticRegression(C=c, max_iter=1500, class_weight=cw, random_state=42)
                clf.fit(X_tr, y_tr)
                vp = clf.predict(X_va)
                vm = eval_preds(y_va, vp)
                score = (vm["macro_f1"], vm["accuracy"])
                candidates.append((score, f"logreg_C{c}_cw_{cw}", clf, vm))

        # Calibrated LinearSVC captures sharp max-margin boundaries on fused embedding + sparse TF-IDF + structural features
        for c in (0.25, 0.5, 1.0):
            for cw in (None, "balanced"):
                svc = CalibratedClassifierCV(LinearSVC(C=c, class_weight=cw, random_state=42, max_iter=3000), cv=3)
                svc.fit(X_tr, y_tr)
                vp = svc.predict(X_va)
                vm = eval_preds(y_va, vp)
                score = (vm["macro_f1"], vm["accuracy"])
                candidates.append((score, f"cal_svc_C{c}_cw_{cw}", svc, vm))

        candidates.sort(key=lambda x: x[0], reverse=True)
        _, best_name, best_clf, best_val = candidates[0]
        print(f"[{track_name}] {target}: selected {best_name} | val acc={best_val['accuracy']:.4f} f1={best_val['macro_f1']:.4f}", flush=True)

        t_pred = best_clf.predict(X_te)
        te_metrics = eval_preds(y_te, t_pred)
        te_conf = Counter((yt, yp) for yt, yp in zip(y_te, t_pred) if yt != yp)

        fi_metrics = eval_preds(y_fi, best_clf.predict(X_fi)) if fi else None

        entry = {
            "selected_by_validation": best_name,
            "train_classes": len(set(y_tr)),
            "test_classes": len(set(y_te)),
            "unseen_test_classes": sorted(set(y_te) - set(y_tr)),
            "validation": best_val,
            "testing": te_metrics,
            "final_untouched_v2": fi_metrics,
            "meets_95_acc_90_f1_on_test": (te_metrics["accuracy"] >= 0.95 and te_metrics["macro_f1"] >= 0.90),
            "top_test_confusions": [{"true": a, "pred": b, "count": n} for (a, b), n in te_conf.most_common(8)],
        }
        if target == "risk_level" and "high" in set(y_te):
            tp_hr = sum(1 for yt, yp in zip(y_te, t_pred) if yt == "high" and yp == "high")
            tot_hr = sum(1 for yt in y_te if yt == "high")
            entry["high_risk_recall_test"] = round(tp_hr / max(1, tot_hr), 4)
        results[target] = entry
        if save_models:
            saved_bundle["targets"][target] = {"model_name": best_name, "estimator": best_clf}

    if save_models:
        ART_OUT.mkdir(parents=True, exist_ok=True)
        joblib.dump(saved_bundle, ART_OUT / f"{track_name}_bundle.joblib")

    return {"split_counts": {k: len(v) for k, v in splits.items()}, "targets": results}


def main() -> None:
    ART_OUT.mkdir(parents=True, exist_ok=True)
    emb_map = load_emb_lookup(EMB_CACHE)

    res_a = train_and_eval_track("track_a_eligible_only", DATA_ROOT / "track_a_eligible_only", emb_map, save_models=True)
    res_b = train_and_eval_track("track_b_expanded", DATA_ROOT / "track_b_expanded", emb_map, save_models=True)

    # Strict promotion eligibility audit: must stay FALSE until all gates + 3,606 pending reviews resolve!
    a_targets_pass = all(v["meets_95_acc_90_f1_on_test"] for v in res_a["targets"].values())
    b_targets_pass = all(v["meets_95_acc_90_f1_on_test"] for v in res_b["targets"].values())

    report = {
        "phase": "Phase 10 Experimental Training (Nomic Semantic Embeddings + TF-IDF + 26 Structural Features)",
        "production_active": False,
        "deployment_eligible": False,
        "active_production_calibrators_untouched": ["answer_calibration:LOCAL_ONLY", "answer_calibration:HYBRID_FREE"],
        "experimental_colab_untouched_inactive": True,
        "human_review_status": {
            "eligible_core_records": 3894,
            "human_approved_imported": 444,
            "quarantined_pending_records": 3606,
            "automatic_approvals": 0,
            "core_high_risk_approved": 0,
        },
        "tracks": {
            "track_a_eligible_only": res_a,
            "track_b_expanded_zero_leakage": res_b,
        },
        "promotion_gates": {
            "track_a_metrics_target_95_90": a_targets_pass,
            "track_b_metrics_target_95_90": b_targets_pass,
            "zero_pending_human_reviews": False,
            "core_high_risk_human_approved": False,
            "expansion_human_reviewed": False,
            "production_activation_permitted": False,
        },
        "remaining_blockers": [
            "3,606 records from CognixRoute_Training_7500 (including all 50 Tier 2 high_risk rows and subjective/perceptual Tier 3 families) remain pending human review.",
            "Phase 10 Track B diverse expansion rows (+354 rows) remain unreviewed (human_approved=False).",
            "Any production switch requires independent runtime E2E verification and zero unreviewed promotion blockers.",
        ],
    }

    (ART_OUT / "measured_phase10_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (DATA_ROOT / "measured_phase10_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "track_a_test": {k: v["testing"] for k, v in res_a["targets"].items()},
        "track_a_final": {k: v["final_untouched_v2"] for k, v in res_a["targets"].items()},
        "track_b_test": {k: v["testing"] for k, v in res_b["targets"].items()},
        "track_b_final": {k: v["final_untouched_v2"] for k, v in res_b["targets"].items()},
        "gates": report["promotion_gates"],
    }, indent=2))


if __name__ == "__main__":
    main()
