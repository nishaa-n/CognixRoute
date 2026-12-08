# CognixRoute optimization report — 6 December 2026

The tested repair improves the installed project, but **does not meet all requested accuracy targets or every research-scale requirement**. All five attached specifications and the latest inline instructions were reviewed. The detailed requirement-by-requirement status is in [REQUIREMENTS_REPAIR_2026.md](REQUIREMENTS_REPAIR_2026.md). Later instructions to preserve the sidebar and simplify Benchmark Arena take precedence over older requests for additional visible controls or a new navigation entry.

## Measured results

| Measurement | Original installed checkpoint | Trained classifier |
|---|---:|---:|
| Legacy audit accuracy (257 unchanged cases) |78.21%|89.49%|
| Final accuracy (87 separately authored requests) |77.01%|87.36%|
| Final macro precision |86.21%|89.71%|
| Final macro recall |77.01%|87.36%|
| Final macro F1 |0.7708|0.8676|
| Final correct / incorrect |67 / 20|76 / 11|

All four requested classifier targets above 95% / F1 above 0.95 remain unmet. The approximate 95% Wilson interval for final accuracy is 78.76–92.79%. There are only three final examples per class, so class-wise estimates are imprecise. These are curated/synthetic and author-written requests, not a representative real-user study. Independent model/tool selection accuracy above 95% has **not** been established; it is not substituted with intent accuracy or answer confidence.

The user's supplied 1,568 training/248 testing/20 errors run was not found. The installed checkpoint reported 1,386 fitted/257 testing/56 errors. All 56 recorded errors were audited and retained in `baseline_error_analysis.json`; all final 11 errors, confusion matrices and class-wise results are in `training_v2.json`. No failed predictions were excluded and the old evaluation set was not changed.

## Actual training

- Request classifier:2,341 training examples;261 separate calibration examples;257 unchanged legacy audit cases;87 final cases;29 intent classes. Word 1–2 gram and character 3–4 gram TF-IDF, six Logistic Regression/LinearSVC configurations, three-fold stratified grouped cross-validation. Vocabulary fitting occurs inside each fold. Balanced class-weight alternatives were evaluated; the best CV model was LinearSVC(C=1). Final performance did not select the model or hyperparameters.
- Temperature scaling used only the 261 calibration examples. All test predictions matched pure-Python JSON inference. Classifier training duration: 6.67 seconds on Apple arm64 CPU. Gemini/foundation model weights were not trained.
- Complexity:1,250 coarse author-reviewed family examples /87 test. Accuracy 83.91%, macro F1 0.8311; grouped CV macro F1 .5627. The candidate was **not activated** because validation was inadequate. Structural complexity safeguards remain active.
- Genuine route telemetry:43 training,22 validation,31 test observations. Ridge regression estimates latency and tokens; logistic regression estimates rubric-defined route success. Held-out latency MAE 2162.16 ms; tokens MAE 91.66; route-success Brier 0.0790. These are small-sample predictions in advanced route metadata, never actual request timings or billed charges. A separately labelled provider-failure predictor is not trained.
- Checkpoints, datasets, scripts, reports and histories persist. The original checkpoint remains archived under `docs/results/repair/intent_model_before.json`. Feedback opinions alone are never trusted correctness labels; deterministic corrections require independent recomputation. Benchmark and final evaluation requests are quarantined from feedback training. Candidate routing policies still require validation before activation. A general longitudinal feedback improvement has not been proven.

## Genuine local execution

35,440 / 35,440 numerical cases passed, including 15,000 arithmetic,10,000 finance,10,000 conversions,200 statistics,120 binomial and 120 small-matrix cases. Independent references use Fraction, Decimal and standard statistics. Every generated case was executed. The first conversion harness incorrectly expected embedded verification; it was corrected to call the actual unit-verification API, and the initial run is retained. This is not a 100,000-case cross-domain AI benchmark.

New local tools support bounded polynomial differentiation/integration and rational square matrices up to 4×4. Expressions use a whitelisted AST; no `eval`, `sympify`, generated shell/code execution or unrestricted symbolic parser is used. Existing financial, statistical, unit and binomial tools are preserved. The three-server probability is.028=2.8%, with zero model calls.

## Actual live paired benchmark

Eight identical cases, adaptive routing versus fixed Medium, with identical reference isolation and shared per-case limits:

| Metric | Adaptive | Fixed Medium |
|---|---:|---:|
| Correct / attempted |8 / 8|8 / 8|
| Mean response time |825.13 ms|608.19 ms|
| Median response time |13.00 ms|544.45 ms|
| Provider tokens |1032|3533|
| Model calls |3|8|
| Tool calls |5|0|
| Estimated API cost (USD) |$0.00041425|$0.00282430|

Estimated cost was 85.33%lower, but adaptive mean latency was 35.67%slower. Eight cases do not establish statistically meaningful or general superiority. Both costs derive from actual provider-reported token usage and stored list pricing; they are not provider billing statements. The initial inadequate-budget run is preserved. Numeric evaluation was repaired to recognize final answer sections and percentage/fraction equivalence, with incorrect-answer regression checks.

## Documents, multimodal processing and verification

Original document bytes and metadata are persisted for new uploads. PDF/TXT/Markdown/DOCX/XLSX/JSON ingestion, previews, original downloads, rename, reindex and deletion are functional. Legacy originals cannot be recovered from an index without re-uploading. A local optional RapidOCR worker actually extracted text from an image-only PDF containing a 2400 rupee travel allowance. OCR is bounded by size/page/image/time limits, runs without credentials and warns about recognition errors.

Retrieval combines stemmedBM 25, a corpus-fitted latent semantic index, hashed cosine and query coverage. Actual 18-question retrieval Recall@5: 83.33%; precision@5:40.93%; MRR:0.8333. The 90%recall target is unmet. Synonym-only questions remain a weakness; this is not a pretrained sentence encoder or BEIR evaluation. Citation-label validity is not answer faithfulness.

Live chart extraction returned 120/180/90/210, total 600 and highestProductD; arithmetic was independently checked, while visual extraction remains unverified. A public Whisper speech fixture was genuinely transcribed and queried. Audio arithmetic counted two occurrences of“country”and computed 2×3=6 in one model call plus local computation; the response is correctly labelled uncertain because the transcript is not independently verified. Audio budget estimates now use duration rather than raw encoded byte size. Empty WAV files are rejected before a provider call.

Live PDF QA and metadata worked without model calls. A generated cited summary received cross-model support checking. Mere valid citations or an absence statement no longer grant a verified badge. Document recovery adds verification before escalating synthesis tier. All displayed metrics come from backend data.

## Interface and persistence

Benchmark Arena has one dataset-source selector with demo/upload/library/Knowledge Base/manual modes. Manual creation exposes only dataset name, question, expected answer, add/remove/save. Omitted task metadata and suitable numeric/exact evaluation are inferred in the backend; independently supplied labels/rubrics remain intact. Inferred labels are marked as such and never count as independent routing ground truth. CSV/JSON template links appear only in the upload dialog. Existing measured comparison, exports and history remain.

Learning evaluation now has readable metrics, a comparison chart, class-wise tables, an expandable confusion matrix and every incorrect prediction. Technical JSON stays available in advanced details and exports.

The desktop shell remains within 100dvh. Final Response appears directly below the execution graph. Response, route, benchmark, document and history panels scroll internally. The input has a complete four-sided border and focus clearance. Navigation resets the page scroll position. History is within existing Execution Traces, preserving the sidebar; it supports type/date/model/status/search/order filters, detail/copy/export/reuse/delete/confirmed-clear. Available document and attachment references can be reused.

## Validation and practical limits

- Backend:191 passed; one upstream Starlette/httpx deprecation warning.
- Frontend:21 passed; lint, type checking and production build passed. Existing large-chunk build warning remains.
- Browser production build:1280×720 and 1440×900 had no document overflow;390×844 allowed vertical scrolling without horizontal overflow. Expanded technical details stayed inside the desktop frame. A real eight-table metadata answer had 241 pxavailable content height and 3645 pxscroll height, with document height equal to viewport. Arithmetic 156 appeared below the graph. All ten uploaded fixture documents and fifty actual local execution records were exercised in an isolated database.
- Production credentials and user database must remain untouched during deployment; a database/code backup and credential hash checks are recorded separately. The installed backend was restarted and the matching checkpoint was verified through its API.
- Existing architecture is a single authenticated local workspace. Multiaccount login, Google OAuth, account-level isolation and a production penetration audit have not been implemented. No public exposure was enabled.
- Advanced and Verifier share an exhausted daily Gemini quota. Light and Medium passed actual connection checks. No new key, billing change or quota bypass was made.
- No NVIDIA GPU was available; no claim of 100%general factual/programming/multimodal correctness, all 10 researchpredictors trained, or 100,000 crossdomainexecution is made. Remaining items are explicitly recorded in traceability.

## Run and reproduce

```bash
cd "/Users/nisha/Downloads/NeuroRoute"
bash start.command
```

If an old instance is running, pressCtrl+Cin its Terminal first. Dependencies have been installed for this local project. For a fresh environment:

```bash
bash setup.command
.venv/bin/python -m pip install -r backend/requirements-train.txt -r backend/requirements-ocr.txt
.venv/bin/python -m pytest -q
cd frontend
npm test
npm run lint
npm run build
```

Training scripts: `scripts.build_repair_dataset`, `scripts.train_repair`, `scripts.train_complexity`, `scripts.train_performance`. Treat the existing final set as consumed: future optimization needs a newly quarantined independent final set. Do not repeatedly tune against these 87 questions or train on benchmark answers. Full raw case results, first failed runs and corrected reruns are retained in `docs/results/repair`.


## Installed execution verification

After restart, the running API loaded `intent-groupcv-v2` with its matching evaluation report. Actual executions returned 156, the server-failure probability 2.8%, and the derivative 9x² + 2 with zero model calls. A factual request returned Tokyo in one model call. All 376 original traces, four documents, seven attachments and two benchmarks retained their original IDs; four verification executions were added. Light and Medium were available. Advanced and Verifier remained quota-exhausted. No credential file or existing database was replaced.

Detailed evidence: `docs/results/repair/installed_execution_validation.json`.
