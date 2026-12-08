#!/usr/bin/env python3
"""Phase 10 Step 10: Build free-tier Google Colab training notebook and dataset package.

Exports synchronized package to:
  - docs/results/phase10_training/colab_package/
  - /Users/nisha/Downloads/CognixRoute_Phase10_Colab_Package.zip
"""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "docs" / "results" / "phase10_training"
PKG_DIR = DATA_ROOT / "colab_package"
DOWNLOADS_ZIP = Path(os.path.expanduser("~/Downloads/CognixRoute_Phase10_Colab_Package.zip"))

TRAIN_COLAB_PY = '''"""Free-Tier Google Colab Supervised Routing Trainer (Track A & Track B).
Uses sentence-transformers (BAAI/bge-small-en-v1.5, MIT license, runs smoothly on free T4 GPU or CPU)
combined with TF-IDF + structural/attachment/domain features. Never activates production automatically."""
import argparse, csv, json, math, re
from collections import Counter
from pathlib import Path
import joblib, numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

TARGETS = ["intent_category", "complexity_level", "risk_level", "expected_execution_pathway"]

def structural_features(row):
    q = row["question"]; low = q.lower(); att = row.get("attachment_type", "none")
    has_att = 1.0 if row.get("has_attachment", "False") == "True" else 0.0
    words = q.split(); digits = len(re.findall(r"\\d", q))
    risk_cue = 1.0 if re.search(r"\\b(dose|dosage|overdose|medication|insulin|antidepressant|lawsuit|custody|savings|guaranteed returns?|self[- ]harm|suicid\\w*)\\b", low) else 0.0
    live_cue = 1.0 if re.search(r"\\b(latest|today'?s?|right now|(?<!electric )(?<!alternating )(?<!direct )(?<!ocean )current(?:ly)?|breaking|live score|stock price|news)\\b", low) else 0.0
    miss_cue = 1.0 if re.search(r"\\b(no (?:photo|image|audio|report|document|earlier message)|haven't attached|have not attached|missing (?:report|photo|audio|document|principal|unit))\\b", low) else 0.0
    meta_cue = 1.0 if re.search(r"\\b(file size|page count|dimensions|resolution|duration|metadata|mime type)\\b", low) else 0.0
    return [
        has_att, 1.0 if att == "pdf" else 0.0, 1.0 if att == "csv" else 0.0,
        1.0 if att == "image" else 0.0, 1.0 if att == "audio" else 0.0,
        1.0 if "```" in q else 0.0, math.log1p(len(q)), math.log1p(len(words)),
        float(q.count("?")), math.log1p(digits), 1.0 if "=" in q else 0.0,
        1.0 if ("%" in q or "percent" in low) else 0.0,
        1.0 if re.search(r"(?:[₹$€£]|\\b(?:inr|usd|rs\\.?)\\b)", low) else 0.0,
        risk_cue, live_cue, miss_cue, meta_cue,
    ]

def load_csv(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/track_b_expanded"))
    ap.add_argument("--out", type=Path, default=Path("outputs_colab"))
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(args.embed_model)

    splits = {s: load_csv(args.data / f"{s}.csv") for s in ("training", "validation", "testing") if (args.data / f"{s}.csv").exists()}
    if (args.data / "final.csv").exists():
        splits["final"] = load_csv(args.data / "final.csv")

    tr, va, te = splits["training"], splits["validation"], splits["testing"]
    wv = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True)
    sc = StandardScaler()

    def feat(rows, fit=False):
        txts = [f"__ATT_{r.get('has_attachment','False').upper()}__ __TYPE_{r.get('attachment_type','none').upper()}__ {r['question']}" for r in rows]
        emb = enc.encode([r["question"] for r in rows], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        xs = np.asarray([structural_features(r) for r in rows], dtype=np.float32)
        if fit:
            xw, xc, xss = wv.fit_transform(txts), cv.fit_transform(txts), sc.fit_transform(xs)
        else:
            xw, xc, xss = wv.transform(txts), cv.transform(txts), sc.transform(xs)
        return sparse.hstack([sparse.csr_matrix(emb * 2.0), xw, xc, sparse.csr_matrix(xss * 0.65)], format="csr")

    X_tr, X_va, X_te = feat(tr, True), feat(va), feat(te)
    X_fi = feat(splits["final"]) if "final" in splits else None

    report = {"production_active": False, "deployment_eligible": False, "embed_model": args.embed_model, "results": {}}
    bundle = {"word_vec": wv, "char_vec": cv, "scaler": sc, "targets": {}}

    for t in TARGETS:
        y_tr, y_va, y_te = [r[t] for r in tr], [r[t] for r in va], [r[t] for r in te]
        best = None
        for C in (1.0, 2.0, 5.0, 10.0):
            for cw in (None, "balanced"):
                clf = LogisticRegression(C=C, max_iter=1500, class_weight=cw, random_state=42).fit(X_tr, y_tr)
                vp = clf.predict(X_va)
                f1 = precision_recall_fscore_support(y_va, vp, average="macro", zero_division=0)[2]
                acc = accuracy_score(y_va, vp)
                if best is None or (f1, acc) > best[0]:
                    best = ((f1, acc), f"logreg_C{C}_{cw}", clf, acc, f1)
        _, name, est, vacc, vf1 = best
        tp = est.predict(X_te)
        t_f1 = precision_recall_fscore_support(y_te, tp, average="macro", zero_division=0)[2]
        t_acc = accuracy_score(y_te, tp)
        entry = {"model": name, "val": {"acc": vacc, "macro_f1": vf1}, "test": {"acc": t_acc, "macro_f1": t_f1}}
        if X_fi is not None:
            fp = est.predict(X_fi); y_fi = [r[t] for r in splits["final"]]
            entry["final"] = {"acc": accuracy_score(y_fi, fp), "macro_f1": precision_recall_fscore_support(y_fi, fp, average="macro", zero_division=0)[2]}
        report["results"][t] = entry
        bundle["targets"][t] = {"name": name, "estimator": est}
        print(t, entry)

    joblib.dump(bundle, args.out / "colab_experimental_bundle.joblib")
    (args.out / "colab_report.json").write_text(json.dumps(report, indent=2, default=float))

if __name__ == "__main__":
    main()
'''

NOTEBOOK_JSON = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "accelerator": "GPU",
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# CognixRoute Phase 10 — Free-Tier Supervised Routing Training (Colab T4 GPU / CPU)\n\n",
                "- Uses **only free open-source dependencies** (`sentence-transformers`, `scikit-learn`, `BAAI/bge-small-en-v1.5`).\n",
                "- Includes **Track A (`track_a_eligible_only`)** (`3,894` human-approved + deterministically validated core + `2,946` validated `intent_dataset_v2`) and **Track B (`track_b_expanded`)** (diverse zero-leakage multi-template expansion).\n",
                "- **Zero quarantined rows included** (`3,606` pending records remain excluded).\n",
                "- Outputs remain **strictly experimental (`production_active=False`)** until human review sign-off and all promotion gates pass (`>=95%` accuracy, `>=90%` macro-F1, `0` pending blockers).",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!pip install -q sentence-transformers scikit-learn scipy joblib\n",
                "!python --version\n",
                "import torch; print('GPU available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Upload or unzip CognixRoute_Phase10_Colab_Package.zip in /content before running\n",
                "import os, zipfile\n",
                "if os.path.exists('CognixRoute_Phase10_Colab_Package.zip'):\n",
                "    with zipfile.ZipFile('CognixRoute_Phase10_Colab_Package.zip') as z:\n",
                "        z.extractall('.')\n",
                "!ls -la data/track_a_eligible_only data/track_b_expanded",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Train & evaluate Track A (Eligible-Only: zero unapproved rows)\n",
                "!python train_phase10_colab.py --data data/track_a_eligible_only --out outputs_track_a\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Train & evaluate Track B (Expanded Zero-Leakage Diverse Multi-Template)\n",
                "!python train_phase10_colab.py --data data/track_b_expanded --out outputs_track_b\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "print('=== Track A Report ===')\n",
                "print(json.dumps(json.load(open('outputs_track_a/colab_report.json')), indent=2))\n",
                "print('=== Track B Report ===')\n",
                "print(json.dumps(json.load(open('outputs_track_b/colab_report.json')), indent=2))",
            ],
        },
    ],
}

README_TXT = """CognixRoute Phase 10 Google Colab Free-Tier Training Package
=============================================================

Contents:
- CognixRoute_Phase10_Training_Colab.ipynb : Ready-to-run Google Colab notebook (Free T4 GPU or CPU, zero paid dependencies)
- train_phase10_colab.py                   : Standalone trainer using BAAI/bge-small-en-v1.5 + TF-IDF + structural features
- data/track_a_eligible_only/              : Strictly approved/validated records ONLY (3,894 core + 2,946 intent_dataset_v2; 0 quarantined/pending rows)
- data/track_b_expanded/                   : Track A + diverse zero-leakage Phase 10 expansion (marked human_approved=False pending review)
- imported_reviews_audit.json              : Exact provenance & human-review import audit (444 approved, 3,606 quarantined, 0 rejected)

Governance:
- Newly trained artifacts remain strictly experimental (`production_active=False`) until remaining human reviews and runtime E2E gates pass.
"""


def main() -> None:
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    (PKG_DIR / "data" / "track_a_eligible_only").mkdir(parents=True, exist_ok=True)
    (PKG_DIR / "data" / "track_b_expanded").mkdir(parents=True, exist_ok=True)

    for sp in ("training.csv", "validation.csv", "testing.csv", "final.csv"):
        src_a = DATA_ROOT / "track_a_eligible_only" / sp
        if src_a.exists():
            shutil.copy2(src_a, PKG_DIR / "data" / "track_a_eligible_only" / sp)
        src_b = DATA_ROOT / "track_b_expanded" / sp
        if src_b.exists():
            shutil.copy2(src_b, PKG_DIR / "data" / "track_b_expanded" / sp)

    shutil.copy2(DATA_ROOT / "imported_reviews_audit.json", PKG_DIR / "imported_reviews_audit.json")
    (PKG_DIR / "train_phase10_colab.py").write_text(TRAIN_COLAB_PY, encoding="utf-8")
    (PKG_DIR / "CognixRoute_Phase10_Training_Colab.ipynb").write_text(json.dumps(NOTEBOOK_JSON, indent=2), encoding="utf-8")
    (PKG_DIR / "README.txt").write_text(README_TXT, encoding="utf-8")

    # Package zip into both Downloads and docs
    pkg_zip = DATA_ROOT / "CognixRoute_Phase10_Colab_Package.zip"
    for zout in (pkg_zip, DOWNLOADS_ZIP):
        with zipfile.ZipFile(zout, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(PKG_DIR.rglob("*")):
                if p.is_file():
                    z.write(p, arcname=p.relative_to(PKG_DIR))

    print(f"Created Colab package -> {DOWNLOADS_ZIP} ({DOWNLOADS_ZIP.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
