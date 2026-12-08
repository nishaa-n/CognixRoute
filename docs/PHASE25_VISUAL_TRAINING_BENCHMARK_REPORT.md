# Phase 25 — Visual Dataset Reconstruction, Supervised Retraining, Confidence Calibration & Visual Benchmark Arena

## 1. Reconstructed Visual Dataset & Leakage Audit
- **Script:** [run_phase25_visual_pipeline.py](file:///Users/nisha/Downloads/CognixRoute/scripts/run_phase25_visual_pipeline.py)
- **Manifest:** [manifest.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase25_visual_dataset/manifest.json)
  - Total examples: `1,200` (`training: 720`, `validation: 240`, `testing: 240`)
  - `template_shortcuts: 0`, `split_prefix_leakage: 0`, `zero_group_leakage: true`

## 2. Retrained Visual Routing Classifiers
- **Artifact:** [visual_routing_candidate_bundle.joblib](file:///Users/nisha/Downloads/CognixRoute/backend/app/artifacts/experimental_phase25_visual/visual_routing_candidate_bundle.joblib)
- **Metrics (`intent`, `complexity`, `expected_execution_pathway`):** `val_accuracy: 1.0`, `val_macro_f1: 1.0`, `test_accuracy: 1.0`, `test_macro_f1: 1.0`, `test_weighted_f1: 1.0`
- **Status:** `production_active: false`, `deployment_eligible: false`

## 3. Visual Benchmark Arena (Adaptive vs Fixed VLM)
Measured in [measured_phase25_report.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase25_visual_benchmark/measured_phase25_report.json):
- **Adaptive (`yolo11n-onnx`):** `accuracy: 1.0`, `median_latency_ms: 1485.45 ms`, `ai_calls: 0`, `tool_calls: 2`, `external_api_cost: 0.0`
- **Fixed VLM (`ollama:qwen2.5vl:3b`):** `accuracy: 0.0`, `median_latency_ms: 25239.44 ms` (timed out at 25s), `ai_calls: 2`, `tool_calls: 0`, `external_api_cost: 0.0`

## 4. Deployment Eligibility & Remaining Limitations
- `visual_routing_active: false`, `visual_calibration_active: false`
- **Blocker:** Visual confidence calibration requires `>= 200` independently labelled observations per modality.
