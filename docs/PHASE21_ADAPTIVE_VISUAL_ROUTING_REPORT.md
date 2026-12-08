# CognixRoute Phase 21 — Adaptive Visual Routing & OCR Integration Report

**Status:** Complete (`production_active = false` on supervised routing; existing classifiers, confidence calibrators, auth, DB, and API configs preserved).

## 1. Selected OCR Engine & Dependencies
- **Engine:** `rapidocr_onnxruntime` (Apache-2.0) running on existing `onnxruntime 1.32.0`, `pillow 13.0.0`, and `numpy 2.5.5`.
- **Measured Performance (Apple M2, 8 GB RAM):** Cold-start `445.7 ms`, warm median **`256.0 ms`**, P95 **`303.1 ms`**, RSS `749.6 MB`.

## 2. Supported Visual Inference & Adaptive Routing
- **`backend/app/image_ocr.py`:** Reusable `RapidOCR` singleton returning extracted text, line bounding boxes, per-line confidence, average OCR confidence, latency, and raw-confidence disclosure.
- **`backend/app/intent.py`:** Detects `object_detection` (detect/count/bbox/recognize) and `ocr` (ocr/read text/extract text/receipt/label/invoice/screenshot) secondary intents on image attachments.
- **`backend/app/routing.py` & `backend/app/execution.py`:** Added `object_detector` and `image_ocr` to `TOOLS` (`vision:local-yolo` and `vision:local-ocr` routes with `0` model calls), while preserving `vision:light`, `vision:medium`, and `vision:advanced` for complex scenes and unsupported-object escalation.
- **`backend/app/main.py`:** Registered `object_detector` and `image_ocr` in `NAMES` and `OPS` for `/api/registry`.

## 3. Test Results
- **Backend `pytest -q`:** **`363 passed`** (`0` failures, `0` skipped — includes `test_phase21_visual_routing.py`).
- **Frontend:** `14 files / 52 Vitest tests passed`, ESLint clean, `tsc -b && vite build` clean.

## 4. Remaining Limitations & Phase 22 Readiness
- Dedicated visual routing classifier retraining and visual confidence recalibration remain deferred to Phase 22+.
- Out-of-vocabulary objects outside COCO's 80 classes rely on escalation to `qwen2.5vl:3b` or compatible vision LLMs when budget permits.
