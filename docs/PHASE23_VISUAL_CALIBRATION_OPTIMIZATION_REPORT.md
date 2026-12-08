# Phase 23 — Visual Confidence Calibration, Recognition Quality Improvement & Speed Optimization

## 1. Phase 22 Dataset Integrity Audit
- Audited `docs/results/phase22_visual_routing/dataset/{training,validation,testing}.csv` (2,160 / 720 / 720 rows).
- **Findings:** Every split contained `unique_image_paths: 1` (reused synthetic `sample_chart.png`) and 100% template/label shortcuts (`(target: ...)` and `[TR/VA/TE-xxxx]` prefixes). This explains the 100% validation/testing routing accuracy reported in Phase 22.
- **Action:** Kept `backend/app/artifacts/experimental_phase22_visual/visual_routing_candidate_bundle.joblib` strictly inactive (`production_active: false`, `deployment_eligible: false`).

## 2. Real-World Object Recognition Evaluation (`yolo11n-onnx`)
Evaluated on real-world COCO sample images (`bus.jpg`, `zidane.jpg`) plus low-light, blurred, and blank variants:
- **Precision / Recall / F1:** `1.0` / `1.0` / `1.0` (`TP=18`, `FP=0`, `FN=0`)
- **Counting Exact-Match Rate:** `1.0` (`5/5` cases)
- **Latency:** Cold warmup `594.21 ms`, Warm median `40.32 ms`, Warm mean `41.45 ms`, Warm P95 `50.6 ms`

## 3. OCR Accuracy & Adaptive Preprocessing (`rapidocr_onnxruntime`)
Updated [image_ocr.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/image_ocr.py) with image quality assessment, selective preprocessing (only triggered when raw OCR is empty or `avg_conf < 0.75`), orientation fallback, and `fallback_recommended` signaling.
- **Clean & mild-degradation fixtures (9/10):** `0.0` CER on 8/9 and `0.05` CER on `low_light_1` with `ops: []` (no unnecessary preprocessing).
- **Overall (10 fixtures):** `mean_cer: 0.105`, `mean_wer: 0.15`, `empty_failure_rate: 0.1` (`blurred_heavy` fails cleanly with `avg_conf: 0.0` and `fallback_recommended: true`).

## 4. Vision LLM Evaluation (`ollama:qwen2.5vl:3b`)
- `common_object`: `ok` (`5740.92 ms`) — `"Electric bus in Madrid."`
- `multi_object_count`: `ok` (`838.25 ms`) — `"4"`
- `scene_description`: `ok` (`1094.39 ms`) — `"A group of people is walking on a street with a blue and white electric bus in the background."`
- External free-tier providers were not invoked in this offline evaluation.

## 5. Visual Confidence Calibration & Deployment Eligibility
- Across `15` collected visual observations: `accuracy: 0.9333`, `ece: 0.0552`, `brier_score: 0.0037`, `high_conf_errors_ge_0_80: 0`.
- **Status:** `visual_calibration_active: false`, `visual_routing_active: false` — sample size (`< 200` per modality) is insufficient for production activation.

## 6. Modified Files
- [image_ocr.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/image_ocr.py)
- [object_detection.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/object_detection.py)
- [run_phase23_visual_eval.py](file:///Users/nisha/Downloads/CognixRoute/scripts/run_phase23_visual_eval.py)
- [measured_phase23_report.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase23_visual_optimization/measured_phase23_report.json)
