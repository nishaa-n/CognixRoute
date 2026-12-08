"""Free-Tier Google Colab Supervised Routing Trainer (Track A & Track B).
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
    words = q.split(); digits = len(re.findall(r"\d", q))
    risk_cue = 1.0 if re.search(r"\b(dose|dosage|overdose|medication|insulin|antidepressant|lawsuit|custody|savings|guaranteed returns?|self[- ]harm|suicid\w*)\b", low) else 0.0
    live_cue = 1.0 if re.search(r"\b(latest|today'?s?|right now|(?<!electric )(?<!alternating )(?<!direct )(?<!ocean )current(?:ly)?|breaking|live score|stock price|news)\b", low) else 0.0
    miss_cue = 1.0 if re.search(r"\b(no (?:photo|image|audio|report|document|earlier message)|haven't attached|have not attached|missing (?:report|photo|audio|document|principal|unit))\b", low) else 0.0
    meta_cue = 1.0 if re.search(r"\b(file size|page count|dimensions|resolution|duration|metadata|mime type)\b", low) else 0.0
    return [
        has_att, 1.0 if att == "pdf" else 0.0, 1.0 if att == "csv" else 0.0,
        1.0 if att == "image" else 0.0, 1.0 if att == "audio" else 0.0,
        1.0 if "```" in q else 0.0, math.log1p(len(q)), math.log1p(len(words)),
        float(q.count("?")), math.log1p(digits), 1.0 if "=" in q else 0.0,
        1.0 if ("%" in q or "percent" in low) else 0.0,
        1.0 if re.search(r"(?:[₹$€£]|\b(?:inr|usd|rs\.?)\b)", low) else 0.0,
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
