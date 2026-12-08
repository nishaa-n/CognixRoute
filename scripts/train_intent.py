"""Train CognixRoute's own intent classifier (TF-IDF + multinomial logistic regression).

* Gemini is NOT trained. Only CognixRoute's lightweight text classifier is.
* Splits come from the dataset (family-disjoint): train / validation / test.
* Hyperparameter C is selected on validation only; test is used once.
* The fitted model is exported as plain JSON (vocabulary, idf, coefficients),
  never pickle, and loaded by backend/app/intent.py with pure-Python inference.
  A parity check asserts the pure-Python predictions equal scikit-learn's.

Usage: python -m scripts.train_intent
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion

DATA = Path("datasets/intent/intent_dataset_v1.jsonl")
ART = Path("backend/app/artifacts/intent_model.json")
REPORT = Path("docs/results/intent_training_report.json")


def load():
    raw = DATA.read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    return rows, hashlib.sha256(raw).hexdigest()


def vectorizers():
    return [
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True,
                                 min_df=2, max_features=6000, token_pattern=r"(?u)\b\w\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), lowercase=True, sublinear_tf=True,
                                 min_df=3, max_features=6000)),
    ]


def main():
    rows, sha = load()
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    fam = {s: {r["family"] for r in v} for s, v in split.items()}
    assert not (fam["train"] & fam["test"]) and not (fam["train"] & fam["validation"]) and not (fam["validation"] & fam["test"]), "family leakage"
    texts = {s: [r["text"] for r in v] for s, v in split.items()}
    y = {s: [r["intent"] for r in v] for s, v in split.items()}

    best = None
    trials = []
    for C in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        fu = FeatureUnion(vectorizers())
        Xtr = fu.fit_transform(texts["train"])
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(Xtr, y["train"])
        acc = accuracy_score(y["validation"], clf.predict(fu.transform(texts["validation"])))
        f1 = precision_recall_fscore_support(y["validation"], clf.predict(fu.transform(texts["validation"])), average="macro", zero_division=0)[2]
        trials.append({"C": C, "validation_accuracy": round(acc, 4), "validation_macro_f1": round(f1, 4)})
        if best is None or f1 > best[0]:
            best = (f1, C)
    C = best[1]
    # Final fit on train + validation with the selected C; test untouched until now.
    fit_texts = texts["train"] + texts["validation"]
    fit_y = y["train"] + y["validation"]
    fu = FeatureUnion(vectorizers())
    X = fu.fit_transform(fit_texts)
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(X, fit_y)
    pred = clf.predict(fu.transform(texts["test"]))
    labels = list(clf.classes_)
    p, r, f, s = precision_recall_fscore_support(y["test"], pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y["test"], pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y["test"], pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y["test"], pred, labels=labels)
    errors = [{"text": t, "true": a, "pred": b} for t, a, b in zip(texts["test"], y["test"], pred) if a != b]

    word, char = fu.transformer_list[0][1], fu.transformer_list[1][1]
    coef = clf.coef_
    artifact = {
        "model_version": "intent-tfidf-lr-1",
        "dataset": str(DATA), "dataset_version": "intent_dataset_v1", "dataset_sha256": sha,
        "training_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "TF-IDF (word 1-2gram + char_wb 3-4gram, sublinear tf, l2 per block) + multinomial logistic regression",
        "hyperparameters": {"C": C, "max_iter": 3000, "word_max_features": 6000, "char_max_features": 6000, "word_min_df": 2, "char_min_df": 3},
        "training_samples": len(fit_texts), "evaluation_samples": len(texts["test"]),
        "feature_schema": {"blocks": ["word", "char"], "n_word": len(word.vocabulary_), "n_char": len(char.vocabulary_)},
        "labels": labels,
        "word": {"vocab": {k: int(v) for k, v in word.vocabulary_.items()}, "idf": [round(float(x), 6) for x in word.idf_]},
        "char": {"vocab": {k: int(v) for k, v in char.vocabulary_.items()}, "idf": [round(float(x), 6) for x in char.idf_]},
        "coef": [[round(float(x), 5) for x in row] for row in coef],
        "intercept": [round(float(x), 6) for x in clf.intercept_],
        "heldout": {"accuracy": round(float(accuracy_score(y["test"], pred)), 4),
                    "macro_precision": round(float(macro[0]), 4), "macro_recall": round(float(macro[1]), 4), "macro_f1": round(float(macro[2]), 4),
                    "weighted_f1": round(float(weighted[2]), 4)},
        "synthetic_data": True,
    }
    ART.parent.mkdir(parents=True, exist_ok=True)
    ART.write_text(json.dumps(artifact, separators=(",", ":")))

    # Parity: pure-Python inference must reproduce sklearn predictions on the test set.
    sys.path.insert(0, ".")
    from backend.app import intent
    intent.reload_model()
    py_pred = [intent.ml_predict(t)["label"] for t in texts["test"]]
    parity = float(np.mean([a == b for a, b in zip(py_pred, pred)]))

    report = {
        "what_was_trained": "CognixRoute intent classifier only (no Gemini/foundation model training)",
        "dataset_sha256": sha, "examples": {k: len(v) for k, v in split.items()},
        "families": {k: len(v) for k, v in fam.items()}, "synthetic": True,
        "validation_trials": trials, "selected_C": C,
        "heldout_test": artifact["heldout"],
        "per_class": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "misclassified_examples": errors[:60], "misclassified_count": len(errors),
        "pure_python_parity_with_sklearn": parity,
        "caveat": "Test families are unseen templates, but all data is synthetic; real-user accuracy will differ.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"selected_C": C, "heldout": artifact["heldout"], "parity": parity, "trials": trials}, indent=2))
    if parity < 0.999:
        raise SystemExit("Parity check failed: pure-Python inference differs from scikit-learn")


if __name__ == "__main__":
    main()
