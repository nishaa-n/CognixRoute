# Phase 22 — Visual Routing Training and Vision API Performance Evaluation

## 1. Overview
Phase 22 prepared a zero-leakage 3,600-example visual routing dataset, evaluated the local `yolo11n-onnx` object detector and `rapidocr_onnxruntime` OCR engine on labelled fixtures, and trained experimental visual routing policy candidates (`production_active: false`, `deployment_eligible: false`). All existing Phase 1–21 text/math/doc classifiers, confidence calibrators, authentication, UI, and API credentials were preserved untouched.

## 2. Visual Dataset Preparation
- **Script:** [run_phase22_visual_pipeline.py](file:///Users/nisha/Downloads/CognixRoute/scripts/run_phase22_visual_pipeline.py)
- **Output directory:** `docs/results/phase22_visual_routing/dataset/`
  - [training.csv](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase22_visual_routing/dataset/training.csv): 2,160 examples
  - [validation.csv](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase22_visual_routing/dataset/validation.csv): 720 examples
  - [testing.csv](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase22_visual_routing/dataset/testing.csv): 720 examples
- **Leakage check:** `zero_leakage: true`

## 3. Local Object Detector & OCR Evaluation
All measurements recorded in [measured_phase22_report.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase22_visual_routing/measured_phase22_report.json):

### 3.1 `yolo11n-onnx` (`CPUExecutionProvider`)
- **Cold latency:** `457.64 ms`
- **Warm median latency:** `35.28 ms`
- **Warm P95 latency:** `39.21 ms`
- **Blank-image false positives:** `0`
- **RSS memory:** `264.0 MB`

### 3.2 `rapidocr_onnxruntime`
- **Median latency:** `204.96 ms`
- **Mean CER / WER across 5 fixtures:** `0.26` CER / `0.60` WER
  - `clean_invoice`: CER `0.0`
  - `clean_label`: CER `0.1333`
  - `blurred` (Gaussian blur `radius=1.8`): CER `1.0` (fails cleanly with empty hypothesis `hyp=""` and `avg_conf=0.0`)
  - `rotated`: CER `0.1667`
  - `low_light`: CER `0.0`

## 4. Experimental Visual Routing Candidates
- **Artifact:** [visual_routing_candidate_bundle.joblib](file:///Users/nisha/Downloads/CognixRoute/backend/app/artifacts/experimental_phase22_visual/visual_routing_candidate_bundle.joblib)
- **Model family:** `logreg_C0.5` for `intent`, `complexity`, and `expected_execution_pathway`
- **Validation / Test scores:** `val=(1.0, 1.0)`, `test=(1.0, 1.0)`
- **Safety flags:** `production_active: false`, `deployment_eligible: false`

## 5. Limitations & Next Steps
- Experimental visual routing candidates remain inactive (`production_active: false`, `deployment_eligible: false`) pending human review and promotion governance.
- Heavy Gaussian blur (`radius=1.8`) causes `rapidocr_onnxruntime` to return empty hypotheses; downstream routing should fall back to vision-capable LLMs when OCR confidence is `0.0`.
