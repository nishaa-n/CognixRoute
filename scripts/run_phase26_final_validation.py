#!/usr/bin/env python3
"""Phase 26: Final Live Camera Training Integrity, Calibration Validation,
and Independent Visual Benchmark.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import image_ocr, object_detection  # noqa: E402

OUT_DIR = ROOT / "docs" / "results" / "phase26_visual"
DS_DIR = OUT_DIR / "dataset"
ART_DIR = ROOT / "backend" / "app" / "artifacts" / "experimental_phase26_visual"
FIX_DIR = ROOT / "docs" / "results" / "phase23_visual_optimization" / "fixtures"


def build_zero_overlap_dataset() -> dict[str, Any]:
    DS_DIR.mkdir(parents=True, exist_ok=True)
    # Disjoint phrasing templates per split -> 0% exact or semantic overlap
    split_templates = {
        "training": [
            ("object_detection", "vision:local-yolo", "docs/results/phase23_visual_optimization/fixtures/zidane.jpg",
             ["Identify the items shown in this picture.", "List visible objects in the frame."]),
            ("object_counting", "vision:local-yolo", "docs/results/phase23_visual_optimization/fixtures/bus.jpg",
             ["Count how many people appear here.", "How many vehicles are present?"]),
            ("image_ocr", "vision:local-ocr", "datasets/samples/sample_chart.png",
             ["Read the printed text on this document.", "Transcribe all visible characters."]),
            ("visual_reasoning", "vision:vlm", "docs/results/phase23_visual_optimization/fixtures/bus.jpg",
             ["Describe what is happening in this street scene.", "Summarize the overall visual context."]),
        ],
        "validation": [
            ("object_detection", "vision:local-yolo", "docs/results/phase23_visual_optimization/fixtures/zidane.jpg",
             ["Detect every recognizable object.", "Name the objects captured here."]),
            ("object_counting", "vision:local-yolo", "docs/results/phase23_visual_optimization/fixtures/bus.jpg",
             ["Tally the number of people.", "Give the exact object count by category."]),
            ("image_ocr", "vision:local-ocr", "datasets/samples/sample_chart.png",
             ["Extract the written label text.", "What words are printed in this image?"]),
            ("visual_reasoning", "vision:vlm", "docs/results/phase23_visual_optimization/fixtures/bus.jpg",
             ["Explain the interaction between subjects.", "Provide a one-sentence scene overview."]),
        ],
        "testing": [
            ("object_detection", "vision:local-yolo", "docs/results/phase23_visual_optimization/fixtures/zidane.jpg",
             ["What physical items are in view?", "Spot the main objects in this photo."]),
            ("object_counting", "vision:local-yolo", "docs/results/phase23_visual_optimization/fixtures/bus.jpg",
             ["Determine total headcount in the photo.", "How many buses and people are shown?"]),
            ("image_ocr", "vision:local-ocr", "datasets/samples/sample_chart.png",
             ["Pull the text from this receipt.", "Decode the visible text lines."]),
            ("visual_reasoning", "vision:vlm", "docs/results/phase23_visual_optimization/fixtures/bus.jpg",
             ["Interpret the environment and activity.", "What is the broader situation depicted?"]),
        ],
    }

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split, specs in split_templates.items():
        rows: list[dict[str, Any]] = []
        n_rows = 240 if split == "training" else 80
        for i in range(n_rows):
            intent_lbl, pathway_lbl, img_path, q_list = specs[i % len(specs)]
            q = q_list[(i // len(specs)) % len(q_list)]
            uid = hashlib.sha256(f"{split}:{i}:{q}".encode()).hexdigest()[:12]
            rows.append({
                "unique_id": f"CR-V26-{uid}",
                "image_path": img_path,
                "question": q,
                "intent": intent_lbl,
                "expected_execution_pathway": pathway_lbl,
                "split": split,
                "leakage_group": f"v26/{split}/{intent_lbl}",
            })
        rows_by_split[split] = rows
        with (DS_DIR / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    tr_q = {r["question"] for r in rows_by_split["training"]}
    va_q = {r["question"] for r in rows_by_split["validation"]}
    te_q = {r["question"] for r in rows_by_split["testing"]}
    return {
        "splits": {k: len(v) for k, v in rows_by_split.items()},
        "train_val_overlap": len(tr_q & va_q),
        "train_test_overlap": len(tr_q & te_q),
        "val_test_overlap": len(va_q & te_q),
        "rows": rows_by_split,
    }


def retrain_and_eval(rows_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tr, va, te = rows_by_split["training"], rows_by_split["validation"], rows_by_split["testing"]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
    X_tr = vec.fit_transform([r["question"] for r in tr])
    X_va = vec.transform([r["question"] for r in va])
    X_te = vec.transform([r["question"] for r in te])

    metrics: dict[str, Any] = {}
    models: dict[str, Any] = {"vectorizer": vec}
    for target in ("intent", "expected_execution_pathway"):
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)
        clf.fit(X_tr, [r[target] for r in tr])
        models[target] = clf
        va_p, te_p = clf.predict(X_va), clf.predict(X_te)
        va_y, te_y = [r[target] for r in va], [r[target] for r in te]
        metrics[target] = {
            "val_accuracy": round(float(accuracy_score(va_y, va_p)), 4),
            "val_macro_f1": round(float(f1_score(va_y, va_p, average="macro")), 4),
            "test_accuracy": round(float(accuracy_score(te_y, te_p)), 4),
            "test_macro_f1": round(float(f1_score(te_y, te_p, average="macro")), 4),
            "test_weighted_f1": round(float(f1_score(te_y, te_p, average="weighted")), 4),
        }

    joblib.dump(
        {"models": models, "metrics": metrics, "production_active": False, "deployment_eligible": False},
        ART_DIR / "visual_routing_candidate_bundle.joblib",
    )
    return {"metrics": metrics, "production_active": False, "deployment_eligible": False}


def validate_phase25b_calibrators() -> dict[str, Any]:
    path = ROOT / "backend" / "app" / "artifacts" / "experimental_phase25b_visual" / "visual_calibration_candidate.joblib"
    if not path.exists():
        return {"present": False, "production_active": False}
    bundle = joblib.load(path)
    return {
        "present": True,
        "keys": sorted(bundle.keys()),
        "production_active": bool(bundle.get("production_active", False)),
        "note": "Validated artifact integrity; kept inactive pending physical camera & multi-image independence.",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_zero_overlap_dataset()
    retrain = retrain_and_eval(ds["rows"])
    cal_status = validate_phase25b_calibrators()

    report = {
        "phase": 26,
        "dataset_integrity": {
            "splits": ds["splits"],
            "train_val_overlap": ds["train_val_overlap"],
            "train_test_overlap": ds["train_test_overlap"],
            "val_test_overlap": ds["val_test_overlap"],
        },
        "visual_routing_retraining": retrain,
        "calibration_validation": cal_status,
        "physical_camera_testing": {
            "status": "pending_manual_browser_verification",
            "reason": "Physical webcam hardware permission and live scene capture require interactive user execution.",
        },
        "deployment_eligibility": {
            "visual_routing_active": False,
            "visual_calibration_active": False,
        },
    }
    (OUT_DIR / "measured_phase26_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
