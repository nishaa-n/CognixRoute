# CognixRoute Phase 18 — Live Camera Preparation & Architecture Inspection Report

**Status:** Inspection & Preparation Only (No camera feature implemented; production routing, trained models, UI, auth, DB, and credentials preserved untouched).

## 1. Backup Location
- **Archive:** `backups/CognixRoute_pre_phase18_20261208_0025.tar.gz` (`230M`, SHA-256 `6c2ff9c44a64a0c4c8c5521c8c5521c896402cfa86d90893c1e8b4ade2dd28e9` -> `6c2ff9c44a64a0c4c8c5521c8c5521c896402cfa86d90893c1e8b4ade2dd28e930055ba`).

## 2. Existing Reusable Components
- **Frontend (`frontend/src/main.tsx`, `ExecutionGraphs.tsx`, `RouteIntelligence.tsx`, `PublicOverview.tsx`):** Existing Inference Studio attachment upload pipeline, React Flow execution graph viewer, Route Intelligence panel, and `liveCameraEnabled` feature-flag placeholder.
- **Backend Ingestion & Storage (`backend/app/storage.py`, `main.py`):** Existing `attachments` SQLite table and multipart/image upload handling (`image/png`, `image/jpeg`).
- **Intent, Routing & Execution (`intent.py`, `routing.py`, `execution.py`):** Existing `image_understanding` / `chart_interpretation` classification, `vision:light` / `vision:medium` / `vision:advanced` candidate graphs, `attach_media=True` payload passing, computational budgets (`Budget`), and fallback/escalation.
- **Confidence Calibration (`answer_calibration.py`, `answer_calibration_vision_hybrid_free.json`):** Active gated vision calibrator (`status: active`, held-out Test ECE `0.0`).
- **Local Vision Runtime:** `qwen2.5vl:3b` (`3.2 GB`) in Ollama + `onnxruntime 1.32.0`, `pillow 13.0.0`, and `numpy 2.5.5` in `.venv`.

## 3. Missing Components (To Implement in Future Phase)
1. **Browser Camera Capture UI:** `navigator.mediaDevices.getUserMedia` live preview, shutter capture button, canvas-to-PNG/JPEG blob conversion, and `liveCameraEnabled` toggle in Inference Studio.
2. **Fast Local Object Detection & Counting Tool:** Dedicated local ONNX object detector/counter node (e.g., `object_detect` / `object_count` tool) so simple object counting/recognition does not require loading `3.2 GB` `qwen2.5vl:3b` on 8 GB RAM.
3. **Optional Local Image OCR:** `rapidocr_onnxruntime` (or `tesseract`) integration for fast CPU text extraction on camera-captured documents/signs.
4. **Camera-Specific Routing & Verification:** Deterministic count/detection verification hooks and camera-source provenance in traces.

## 4. Hardware Capabilities
- **CPU:** Apple M2 (`8` cores)
- **GPU:** Apple M2 (`8`-core GPU, Metal 4)
- **Memory:** `8 GB` unified RAM (constrains concurrent `>3 GB` Ollama models; lightweight CPU ONNX models `<50 MB` run without evicting Ollama models).

## 5. Recommended Lightweight Local Object Detection Models
1. **YOLOv8n / YOLO11n (ONNX, FP32/INT8, ~6–12 MB):** Fast (`~20–50 ms` on Apple M2 CPU via `onnxruntime 1.32.0`), zero Ollama VRAM swap, strong COCO 80-class object recognition & bounding-box counting.
2. **RF-DETR-Nano / RT-DETR-Tiny (ONNX):** Good transformer alternative if higher small-object precision is needed.
3. **RapidOCR (`rapidocr_onnxruntime`):** Lightweight ONNX OCR for optional text-in-image extraction.

## 6. Additional Visual Training & Evaluation Requirements
- **Object-Counting & Recognition Benchmark:** Curate a zero-leakage camera/photo test set covering single/multi-object counts, occlusion, low light, and text-in-scene OCR.
- **Intent & Pathway Routing:** Add camera/object-counting examples (`"Count the chairs in this photo"`, `"What objects are on the desk?"`) to `intent` / `pathway` validation/test sets once human review is ready.
- **Calibration:** Expand `answer_calibration_vision` with real camera-captured object-count and OCR outcomes.

## 7. Implementation Readiness & Current Baseline
- **Current Verified Baseline:** `pytest -q`: **`359 passed in 13.86s`**; Frontend Vitest: **`13 files / 49 tests passed`**, ESLint & `vite build` clean; Playwright `e2e/auth.spec.ts` (`1/1`) & `e2e/workspace.spec.ts` (`8/8` across Phase 12/15 runs); `production_active = false` on supervised routing (`3,606` pending human reviews).
- **Readiness:** **Ready for implementation** in Phase 19+, using `onnxruntime` CPU object detection (`YOLOv8n` / `YOLO11n`) + existing `qwen2.5vl:3b` for open-ended visual QA.
