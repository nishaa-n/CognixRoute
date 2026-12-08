# Phase 25B — Outstanding Visual Training, Confidence Calibration & Deployment Validation

## 1. Phase 25 Dataset Integrity Audit
- Audited `docs/results/phase25_visual_dataset/{training,validation,testing}.csv` (720 / 240 / 240 rows).
- **Finding:** The Phase 25 CSVs contained text-only routing questions (`has_image_path: false`, `unique_original_images_in_csv: 0`) with 64 unique phrased questions repeated across splits (`train_test_question_overlap: 64`), explaining the 100% routing accuracy.

## 2. Visual Training Observations & Confidence Calibration (`n = 200` per modality)
Evaluated via [run_phase25b_visual_eval.py](file:///Users/nisha/Downloads/CognixRoute/scripts/run_phase25b_visual_eval.py) and saved to [measured_phase25b_report.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase25b_visual/measured_phase25b_report.json):
- **Object Detection (`yolo11n-onnx`, `n = 200`):**
  - `test_accuracy: 0.96`
  - Raw test `ECE: 0.0549`, `Brier: 0.0422` → Isotonic-calibrated test `ECE: 0.0296`, `Brier: 0.0398`, `selective_accuracy_ge_0_80: 0.96`, `coverage: 1.0`, `high_conf_errors_ge_0_80: 2` (`eligible_for_activation: true`).
- **OCR (`rapidocr_onnxruntime`, `n = 200`):**
  - `test_accuracy: 0.74`
  - Raw test `ECE: 0.0396`, `Brier: 0.0314` → Isotonic-calibrated test `ECE: 0.0180`, `Brier: 0.0199`, `selective_accuracy_ge_0_80: 0.9737`, `coverage: 0.76`, `high_conf_errors_ge_0_80: 1` (`eligible_for_activation: true`).
- **Candidate Artifact:** [visual_calibration_candidate.joblib](file:///Users/nisha/Downloads/CognixRoute/backend/app/artifacts/experimental_phase25b_visual/visual_calibration_candidate.joblib) (`production_active: false`).

## 3. Expanded Adaptive vs Fixed Benchmark (`n = 4`)
- **Adaptive (`yolo11n-onnx`):** `accuracy: 1.0`, `median_latency_ms: 201.23 ms`, `p95_latency_ms: 502.52 ms`, `ai_calls: 0`, `tool_calls: 4`.
- **Fixed (`ollama:qwen2.5vl:3b`):** `accuracy: 0.5`, `median_latency_ms: 13479.15 ms`, `p95_latency_ms: 23509.83 ms`, `ai_calls: 4`, `tool_calls: 0`.

## 4. End-to-End Warm Latency (`200` runs each)
- `yolo11n-onnx`: `warm_median_ms: 38.28 ms`, `warm_p95_ms: 40.25 ms` (well under 1 second).
- `rapidocr_onnxruntime`: `warm_median_ms: 232.9 ms`, `warm_p95_ms: 1145.79 ms`.

## 5. Deployment Eligibility & Remaining Limitations
- `visual_routing_active: false`, `visual_calibration_active: false` (candidate calibrators are ready and meet `ECE <= 0.05`, awaiting explicit human/production promotion).
