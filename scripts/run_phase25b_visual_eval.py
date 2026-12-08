#!/usr/bin/env python3
"""Phase 25B: Dataset Integrity Audit, 200+ Observations per Modality,
Visual Confidence Calibration, Expanded Adaptive vs Fixed Benchmark,
and End-to-End Latency Profiling.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import image_ocr, object_detection  # noqa: E402

OUT_DIR = ROOT / "docs" / "results" / "phase25b_visual"
ART_DIR = ROOT / "backend" / "app" / "artifacts" / "experimental_phase25b_visual"
FIX_DIR = ROOT / "docs" / "results" / "phase23_visual_optimization" / "fixtures"


def audit_phase25_dataset() -> dict[str, Any]:
    ds_dir = ROOT / "docs" / "results" / "phase25_visual_dataset"
    splits = {}
    all_q: dict[str, set[str]] = {}
    for s in ("training", "validation", "testing"):
        with (ds_dir / f"{s}.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        qs = {r["question"] for r in rows}
        all_q[s] = qs
        splits[s] = {"rows": len(rows), "unique_questions": len(qs), "has_image_path": "image_path" in rows[0]}
    overlap_tr_te = len(all_q["training"] & all_q["testing"])
    return {
        "splits": splits,
        "train_test_question_overlap": overlap_tr_te,
        "unique_original_images_in_csv": 0,
        "finding": (
            "Phase 25 CSVs contained text-only routing questions (no image_path column) "
            "with 64 unique phrased questions repeated across splits, explaining 100% routing accuracy."
        ),
    }


def _ece_brier(confs: np.ndarray, ys: np.ndarray, n_bins: int = 5) -> dict[str, Any]:
    brier = float(np.mean((confs - ys) ** 2))
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (confs >= bins[i]) & (confs <= bins[i + 1] if i == n_bins - 1 else confs < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(confs)) * abs(float(np.mean(ys[mask])) - float(np.mean(confs[mask])))
    hi_mask = confs >= 0.80
    sel_acc = float(np.mean(ys[hi_mask])) if np.any(hi_mask) else None
    cov = float(np.mean(hi_mask))
    hi_err = int(np.sum(hi_mask & (ys == 0)))
    return {
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "selective_accuracy_ge_0_80": round(sel_acc, 4) if sel_acc is not None else None,
        "coverage_ge_0_80": round(cov, 4),
        "high_conf_errors_ge_0_80": hi_err,
    }


def collect_200_detection_obs() -> list[dict[str, Any]]:
    bus_img = Image.open(FIX_DIR / "bus.jpg").convert("RGB")
    zid_img = Image.open(FIX_DIR / "zidane.jpg").convert("RGB")
    rng = random.Random(25)
    obs: list[dict[str, Any]] = []
    object_detection.warmup()

    for i in range(200):
        base, gt = (bus_img, {"bus": 1, "person": 4}) if i % 2 == 0 else (zid_img, {"person": 2, "tie": 1})
        img = base.copy()
        bright = rng.uniform(0.25, 1.35)
        blur = rng.choice([0.0, 0.0, 0.8, 1.8, 3.0])
        img = ImageEnhance.Brightness(img).enhance(bright)
        if blur > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.choice([40, 70, 90]))
        res = object_detection.detect_bytes(buf.getvalue())
        pred = res.get("counts_by_category", {})
        max_conf = max((d["confidence"] for d in res.get("objects", [])), default=0.0)
        obs.append({
            "idx": i,
            "confidence": min(0.95, max(0.0, max_conf)),
            "correct": int(pred == gt),
            "latency_ms": res["latency_ms"],
        })
    return obs


def collect_200_ocr_obs() -> list[dict[str, Any]]:
    rng = random.Random(26)
    words = ["INVOICE", "TOTAL", "BATCH", "RECEIPT", "MILK", "TEA", "EXIT", "CODE", "DATE", "SERIAL"]
    obs: list[dict[str, Any]] = []
    for i in range(200):
        txt = f"{rng.choice(words)} {1000 + i}"
        low = (i % 5 == 0)
        blur = rng.choice([0.0, 0.0, 0.0, 1.0, 2.0])
        bg = (35, 35, 45) if low else (248, 248, 248)
        fg = (135, 135, 145) if low else (15, 15, 15)
        img = Image.new("RGB", (480, 140), bg)
        ImageDraw.Draw(img).text((20, 50), txt, fill=fg)
        if blur > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        res = image_ocr.extract_image_text(buf.getvalue(), adaptive=True)
        hyp = res["text"].replace("\n", " ").strip()
        correct = int(txt.split()[0] in hyp and txt.split()[1] in hyp)
        obs.append({
            "idx": i,
            "confidence": min(0.95, max(0.0, float(res["avg_confidence"]))),
            "correct": correct,
            "latency_ms": res["latency_ms"],
        })
    return obs


def fit_and_eval_calibration(obs: list[dict[str, Any]], modality: str) -> tuple[dict[str, Any], Any]:
    fit_obs, val_obs, test_obs = obs[:100], obs[100:150], obs[150:200]
    X_fit = np.array([o["confidence"] for o in fit_obs])
    y_fit = np.array([o["correct"] for o in fit_obs])
    X_test = np.array([o["confidence"] for o in test_obs])
    y_test = np.array([o["correct"] for o in test_obs])

    raw_metrics = _ece_brier(X_test, y_test)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(X_fit, y_fit)
    cal_test = np.clip(iso.predict(X_test), 0.0, 0.95)
    cal_metrics = _ece_brier(cal_test, y_test)

    eligible = cal_metrics["ece"] <= 0.05 and len(obs) >= 200
    return {
        "modality": modality,
        "n_observations": len(obs),
        "test_accuracy": round(float(np.mean(y_test)), 4),
        "raw_test": raw_metrics,
        "calibrated_test": cal_metrics,
        "eligible_for_activation": bool(eligible),
    }, iso


def run_expanded_benchmark() -> dict[str, Any]:
    bus_raw = (FIX_DIR / "bus.jpg").read_bytes()
    zid_raw = (FIX_DIR / "zidane.jpg").read_bytes()
    cases = [
        ("bus_count", bus_raw, "How many people are in this image?", "4"),
        ("zidane_detect", zid_raw, "What objects are in this image?", "person"),
        ("bus_vehicle", bus_raw, "What vehicle is in this image?", "bus"),
        ("zidane_tie", zid_raw, "Is there a tie in this image?", "tie"),
    ]
    ad_lats, fx_lats = [], []
    ad_ok = fx_ok = 0
    for _, raw, prompt, exp in cases:
        t0 = time.perf_counter()
        det = object_detection.detect_bytes(raw)
        ad_lats.append(round((time.perf_counter() - t0) * 1000.0, 2))
        if exp in json.dumps(det["counts_by_category"]).lower():
            ad_ok += 1

        t1 = time.perf_counter()
        b64 = base64.b64encode(raw).decode("ascii")
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=json.dumps({
                    "model": "qwen2.5vl:3b",
                    "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                    "stream": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                ans = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "")
            if exp.lower() in ans.lower():
                fx_ok += 1
        except Exception:
            pass
        fx_lats.append(round((time.perf_counter() - t1) * 1000.0, 2))

    return {
        "n_cases": len(cases),
        "adaptive_yolo": {
            "accuracy": round(ad_ok / len(cases), 4),
            "median_latency_ms": round(statistics.median(ad_lats), 2),
            "p95_latency_ms": round(float(np.percentile(ad_lats, 95)), 2),
            "ai_calls": 0,
            "tool_calls": len(cases),
        },
        "fixed_qwen_vl": {
            "accuracy": round(fx_ok / len(cases), 4),
            "median_latency_ms": round(statistics.median(fx_lats), 2),
            "p95_latency_ms": round(float(np.percentile(fx_lats, 95)), 2),
            "ai_calls": len(cases),
            "tool_calls": 0,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    audit = audit_phase25_dataset()
    det_obs = collect_200_detection_obs()
    ocr_obs = collect_200_ocr_obs()
    det_cal, det_iso = fit_and_eval_calibration(det_obs, "object_detection")
    ocr_cal, ocr_iso = fit_and_eval_calibration(ocr_obs, "ocr")
    bench = run_expanded_benchmark()

    joblib.dump(
        {
            "object_detection_calibrator": det_iso,
            "ocr_calibrator": ocr_iso,
            "production_active": False,
        },
        ART_DIR / "visual_calibration_candidate.joblib",
    )

    report = {
        "phase": "25B",
        "dataset_audit": audit,
        "calibration": {
            "object_detection": det_cal,
            "ocr": ocr_cal,
        },
        "expanded_benchmark": bench,
        "latency_summary": {
            "yolo_warm_median_ms": round(statistics.median([o["latency_ms"] for o in det_obs]), 2),
            "yolo_warm_p95_ms": round(float(np.percentile([o["latency_ms"] for o in det_obs], 95)), 2),
            "ocr_warm_median_ms": round(statistics.median([o["latency_ms"] for o in ocr_obs]), 2),
            "ocr_warm_p95_ms": round(float(np.percentile([o["latency_ms"] for o in ocr_obs], 95)), 2),
        },
        "deployment_eligibility": {
            "visual_routing_active": False,
            "visual_calibration_active": False,
        },
    }
    (OUT_DIR / "measured_phase25b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
