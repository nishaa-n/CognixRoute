# Repair API and storage additions

All endpoints use the existing `X-API-Key` workspace access token when configured. Credentials stay in the backend environment. This is a single-user workspace, not a multiaccount service. Existing API documentation remains available at `/docs`.

| Endpoint | Purpose |
|---|---|
| GET `/api/intent-model` | Persisted classifier and matched evaluation report; complexity and real-telemetry predictor reports |
| POST `/api/runs/{id}/feedback` | Record an opinion/correction; only independently recomputed local corrections can become trusted training labels |
| GET `/api/history` | Search/filter activity by mode, type, date, status, model and order |
| DELETE `/api/history/{kind}/{id}` | Delete an activity record; source documents and deployed models stay saved |
| DELETE `/api/history?confirm=true&mode=live` | Confirmed activity clearing; preserves source files, observations and checkpoints |
| GET `/api/documents/{id}/preview` | Extracted source chunks and page/section labels |
| GET `/api/documents/{id}/download` | Download retained original bytes; legacy indices without originals return an explicit404 |
| PATCH `/api/documents/{id}` | Rename a source and its metadata |
| POST `/api/documents/{id}/reindex` | Re-extract and index retained original bytes |
| GET `/api/attachments/{id}/metadata` | Restore an existing attachment reference for a reused request |

Dataset parsing/validation/save routes remain under `/api/custom-datasets`; expected answers and independent reference labels never enter inference requests. Inferred labels are explicitly separate from reference labels. Provider tests and reload routes preserve existing credentials and respect quota cooldowns.

## New SQLite tables

- `document_files(id TEXT PRIMARY KEY, mime TEXT, raw BLOB, metadata TEXT)`: original file bytes and actual properties, linked to existing document IDs. Legacy rows remain valid without original bytes.
- `activity_events(id TEXT PRIMARY KEY, kind TEXT, title TEXT, created REAL, details TEXT)`: document/training/load events, alongside existing persisted inference and benchmark records.
- `feedback(id TEXT PRIMARY KEY, trace_id TEXT, payload TEXT)`: redacted corrections, validation status and reason. A positive opinion alone is not factual evidence.

The existing traces, documents, attachments, benchmark datasets, benchmarks, observations and configuration tables are preserved. Original files and chunks are deleted together. Corpus semantic caches are keyed by the exact selected text, so removed or changed source material cannot be reused through a stale document ID.

## Supported local boundaries

Symbolic input is limited to polynomials in x with degree at most8, bounded syntax/coefficients, and square numeric matrices up to4×4. No untrusted Python, shell or symbolic-expression evaluation is enabled. OCR is optional, local and timeout-bounded; install `backend/requirements-ocr.txt` in a fresh environment. Upload and archive expansion limits remain enforced. Current local installation includes the OCR dependencies.
