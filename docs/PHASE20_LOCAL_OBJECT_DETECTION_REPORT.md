# CognixRoute Phase 20 — Fast Local Object Detection & Counting Report

**Status:** Complete (`production_active = false` on supervised routing; existing text/vision/audio calibrators, auth, DB, and API configs preserved).

## 1. Selected Detection Model & Justification
Benchmarked `yolov8n.onnx` (`salim4n/yolov8n-detect-onnx`, 12.8 MB) vs `yolo11n.onnx` (`aaurelions/yolo11n.onnx`, 10.7 MB) on Apple M2 (8 GB unified RAM) across `CPUExecutionProvider` and `CoreMLExecutionProvider`:
- `yolov8n` (`CPUExecutionProvider`): cold `113.0 ms`, warm median `37.1 ms`, P95 `76.8 ms`, RSS `144.5 MB`.
- `yolov8n` (`CoreMLExecutionProvider`): cold `2,261.0 ms`, warm median `5.5 ms`, P95 `7.3 ms`, RSS `237.5 MB`.
- **`yolo11n` (`CPUExecutionProvider`, selected):** cold **`71.8 ms`**, warm median **`35.8 ms`**, P95 **`50.0 ms`**, RSS `274.3 MB` (fastest cold-start, sub-50 ms warm P95, zero CoreML graph compilation stall, zero Ollama VRAM eviction).
- `yolo11n` (`CoreMLExecutionProvider`): cold `2,214.4 ms`, warm median `8.2 ms`, P95 `9.7 ms`, RSS `289.9 MB`.

## 2. Licensing & Supported Categories
- **License:** AGPL-3.0 (Ultralytics YOLO11n).
- **Supported Categories:** 80 COCO object classes (`person`, `bicycle`, `car`, `cat`, `dog`, `bottle`, `cup`, `chair`, `laptop`, `cell phone`, `apple`, `banana`, `orange`, `broccoli`, `carrot`, etc.).

## 3. Implemented Functionality & Modified Files
- **`backend/app/object_detection.py` (new):** Reusable `InferenceSession` (`CPUExecutionProvider`), `warmup()`, letterbox preprocessing (`640x640`), inverse bbox mapping to original image dimensions, class-aware NMS (`conf_thresh=0.25`, `iou_thresh=0.45`), category counting, and raw-confidence disclosure (`"Raw detection confidence; not calibrated answer confidence."`).
- **`backend/app/main.py`:** Added `POST /api/vision/detect` accepting `attachment_id` with `current_owner()` scoping.
- **`frontend/src/LiveCameraPanel.tsx` & `frontend/src/main.tsx`:** Connected `Detect Objects` and `Analyze Captured Image` to `POST /api/vision/detect`, displaying total detected objects, counts by category, per-object labels/confidence/bboxes, and actual inference latency.
- **`tests/test_phase20_object_detection.py` (new):** Unit & endpoint tests for warmup, empty/blank image, invalid image bytes, and `/api/vision/detect`.

## 4. Remaining Limitations
- Dedicated local image OCR (`RapidOCR`) and visual routing retraining remain deferred to subsequent phases.
- Out-of-vocabulary objects outside the 80 COCO classes are not detected by `yolo11n.onnx`.
