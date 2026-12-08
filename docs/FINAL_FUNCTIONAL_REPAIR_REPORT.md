# Final Functional Repair Report


## Functional Repair 1 — Live Camera and Image Inference

Cancelled by the user before completion. The superseding instruction was to remove Live Camera and image inference from the project. Camera controls, detector/OCR modules, dedicated endpoint, image upload acceptance and image routing have been removed. No physical-camera completion is claimed. Saved image records and historical results remain preserved; new inference on those image IDs is blocked. The earlier repair results are not claimed as a completed or deployed feature.


## Functional Repair 1 — Confidence Estimation and Verification

Date: 2026-12-08. **Repair status: PASS.** Initial one-call complex-reasoning preflight was budget-blocked; a final two-call live run completed generation and independent verification, and correctly withheld out-of-domain calibration. No claim of completed calibration training or universal answer accuracy is made.

### Exact root causes and before evidence

1. The current HYBRID_FREE calibrator is logistic regression followed by an isotonic map. Its final two knots are x=0.7665833791165948 and x=0.98453914819188, both y=0.95. Many ordinary answers land on that fitted flat region. The previous runtime rounded probabilities to five decimals; the UI rounded percentages to integers. Consequently multiple genuinely different evidence vectors displayed95%. **The user threshold was not copied into the calibrated estimate.** The classifier's/rules' analysis.confidence and routing expected_quality are separate heuristic signals, not answer correctness probabilities.
2. The old loader trusted status=active and feature names without enforcing deployment validation, coefficient/bound vector lengths, finite values, provider compatibility or a valid monotonic isotonic map. Legacy LOCAL_ONLY is operationally active but lacks passing deployment evidence. Validation ECE=0.06664555 and test ECE=0.14660215 do not establish eligible calibration. It is now rejected without modifying its artifact.
3. Deterministic proofs unnecessarily passed through calibration and could be labelled statistically calibrated. Calibration itself appeared in the accepted-verification status set. Composer checks could accept a verification dictionary without requiring passed=true. Prior-attempt verifier/grounding state could survive replanning. Failed verification could retain an earlier confidence claim. These are now separated or cleared.
4. Recovery contained a low-risk85% shortcut irrespective of a higher configured target. That shortcut is removed; genuine further execution remains bounded by the original budgets and eligibility rules.
5. Real browser testing additionally exposed a clarification response mapping into the fitted95% plateau. Ambiguous/missing-evidence/incomplete outcomes now withhold an answer-confidence probability instead of presenting that response as a calibrated answer.

Read-only snapshots of69 existing trace records and the original artifact configuration are in the evidence folder. Original coding trace ab47c0069bff433d8334806e5c0bec67 has score0.95 with feature complexity0.34 and route quality0.9; this independently reproduces the plateau diagnosis. No historical record was rewritten.

### Changes

- backend/app/answer_calibration.py: eligible compatible inference; finite schema/bounds/map validation; explicit unavailable reasons; modality isolation; no rounding before threshold comparison; plateau metadata. Existing predict() interface retained.
- backend/app/execution.py: evidence-backed verification, per-attempt verifier reset, proof/calibration distinction, missing/incomplete answer withholding, failed-verification confidence clearing, target-respecting bounded recovery.
- frontend/src/RouteIntelligence.tsx: only eligible numerical confidence shown; two decimal percentage rendering; unavailable/proof distinction; explicit verification failure respected; plateau explanation in the existing note. No layout/style redesign.
- frontend/src/RouteIntelligence.test.tsx: precision, target independence and unavailable/verification rendering checks.
- tests/test_confidence_repair.py: targeted invariance, invalid-artifact, evidence, rounding, missing-answer and escalation regression tests. Unit calibration fixtures are labelled fixtures, not training results.
- tests/test_hybrid.py and tests/test_continuation_repairs.py: unit calibration fixtures declare validation gates and bounds; floating point comparisons use approximation rather than assuming rounded inference.
- docs/FINAL_FUNCTIONAL_REPAIR_REPORT.md and docs/results/functional_repair1_confidence/: this report and actual execution/test evidence.

Backup and file hashes: /Users/nisha/Documents/Codex/2026-12-05/g/work/confidence-repair-backup. change-audit.json confirms production calibration configurations equal the original read-only snapshot. No production database, artifact, authentication, dataset, provider key, environment file, training or unrelated interface was edited. All execution writes and temporary accounts were confined to an isolated temporary data directory. Existing application/Ollama processes were not stopped or restarted.

### Actual integration evidence

The existing application ran with isolated data, the real providers and exact copied calibration configuration. Initial integration.json contains30 local HTTP runs (six cases at70%,80%,90%,95%,99%), five further model/availability scenarios, and one rejected image upload. recheck.json adds10 final-version HTTP runs after the missing-input safeguard. Every entry contains the actual request, HTTP status, trace, selected plans/components, verification/confidence/calibration, calls, latency, termination and answer. Submission was HTTP202 and completed trace retrieval HTTP200; image upload HTTP400 confirms removed support stays removed. http.jsonl also records browser submissions and responses, excluding auth bodies/headers.

| Case | Actual result / confidence |
|---|---|
| Arithmetic12×13 |156; deterministic checks passed; internal proof score1, calibrated probability null; all five targets accepted with unchanged proof evidence |
| Conversion5km→m |5,000m; deterministic proof, no provider calls |
| CSV sample_sales.csv |Genuine parsed statistics plus independent row rescan; deterministic proof, no provider calls |
| Missing investment parameters |Clarification requested; final safeguard returns probability null at all five targets |
| PDF policy probation period |Retrieved source evidence passes grounding; LOCAL_ONLY calibration unavailable; remains uncertain rather than inventing a percentage |
| PDF CEO question absent from policy |No relevant passages; no successful verification; numerical confidence unavailable |
| General knowledge Japan capital |Actual ollama:gemma3:1b output Tokyo; fitted HYBRID_FREE probability0.95; not independently verified |
| Programming palindrome function |Actual groq:openai/gpt-oss-120b response; fitted probability0.95; not independently verified; no claim of executing generated code |
| Complex server-latency reasoning |No feasible route: high-risk verification requires two model calls while budget allowed one. Correctly blocked in initial test; final two-call follow-up completed independent verification (reasoning.json), confidence unavailable outside validation bounds |
| LOCAL_ONLY RAM/disk case |Ollama was actually available, so the initial label provider_unavailable is only a test identifier, NOT evidence of an outage. Output incomplete; probability unavailable |
| Unavailable provider, separate actual integration |Separate isolated engine process points Ollama to a deliberately unavailable loopback endpoint; real ConnectError; no_feasible_route; confidence null. No mocked response or stopped Ollama process. Not claimed as a browser HTTP test |
| Missing GEMINI_ONLY calibrator |Actual gemini-3.5-flash-lite answer about ampere; probability unavailable; target not met, no fabricated promotion |
| Image upload |Rejected400 as currently unsupported; Live Camera remains removed |

All35 confidence-bearing recorded evidence sets were reassessed with identical captured analysis, route quality, checks and verifier/grounding output at70%,80%,90%,95%,99%. All35 have invariant score values (replay.json). This is evidence replay, NOT175 fresh model executions. It does not fabricate confidence variation. Distinct probability response is covered by deterministic unit inference on explicit fixture coefficients; no new measured model performance is claimed from those fixtures.

Before→after: eligible real HYBRID_FREE plateau95%→95.00%, intentionally unchanged. Deterministic score1 previously mixed with calibration→Exact checks passed with calibrated_probability=null. Real browser missing-input clarification95.00% before the last safeguard→Unavailable after. Rounding boundary94.99996% stays below95% in the explicit unit test; this is not a measured provider result.

### Calibration compatibility

HYBRID_FREE: existing passing gates, exact nine-feature schema, finite matching bounds, four-knot monotonic isotonic map; eligible only within supported intent groups and observed feature bounds. Existing report has180 training,135 validation,80 test examples. Validation Brier0.03575/NLL0.15787/ECE0.01062; test Brier0.06955/NLL0.26552/ECE0.03988. Test high-confidence bin:63 examples, mean predicted0.95, measured accuracy0.9048. These are artifact-reported historical measurements, not newly trained or independently remeasured accuracy;95% prediction is not95% achieved accuracy. Dataset hash d7b85614fc5e9f474e9ad196386bbc017218afd839bcaed537d8be3095ac2c02.

LOCAL_ONLY: rejected; active flag does not establish deployment eligibility. GEMINI_ONLY: no active compatible artifact, unavailable. Vision: removed, never receives text calibration. Audio: separate artifact lookup only, no text fallback; no audio calibration success claimed by this repair. Constant fitted plateaus are disclosed, not forcibly jittered or rejected merely to create variation. No artifact was retrained, promoted or rewritten.

### Browser and regressions

CUA real browser at127.0.0.1:5198 against isolated backend8021: real cookie login succeeded; reload preserved session. Inference Studio arithmetic target99% displayed Exact checks passed and Deterministically verified with zero model calls. Clarification after the final fix displayed target95%, Estimated confidence Unavailable, Not independently verified and zero calls. Earlier browser observation showed a genuine95.00% plateau explicitly not independently verified. No captured browser console errors. The isolated Vite server logged font-file allowlist warnings caused by its temporary dependency symlinks, plus expected proxy connection refusals during our isolated backend restart; these are not claimed absent and were not production application changes. Existing UI dimensions/layout remained untouched. Google OAuth was not reauthorized interactively; authentication tests passed and its configuration/code was unchanged.

Final backend suite: **378 passed**. Focused final confidence/engine/hybrid suite: **106 passed**. Frontend: **51 passed in13 files**. ESLint: **PASS**. TypeScript + Vite production build: **PASS**, existing bundle-size advisory only. Browser integration described above: **PASS**. Existing regression suites cover provider429/timeouts/fallback and verification escalation with explicitly labelled fault injection; these are not claimed as actual cloud outages. No unnecessary cloud benchmark batch was run.

### Remaining limitations / completion status

**PASS:** repair logic, required target invariance, evidence-backed display, eligible artifact gating, deterministic/source confidence separation, missing calibration, controlled real provider unavailability, regression checks, unchanged camera removal and protected production artifacts.

**BLOCKED / unavailable calibration:** final complex reasoning has complexity0.907, outside the current artifact maximum0.813; probability is unavailable even though groq:openai/gpt-oss-120b generation and groq:openai/gpt-oss-20b independent verification both completed. Actual latency1624.731ms,1311 reported tokens,two attempts. This is the intended safe abstention, not a repair failure. Interactive Google OAuth was not exercised. Successful eligible calibration on every provider is not claimed. Provider-specific calibration outside validated evidence domains remains Unavailable. The existing fitted95% plateau remains intentionally present and its historical error is disclosed; improving its statistical fit would require a separate authorized calibration/training task.

Overall: confidence repair PASS, with the calibration availability and interactive OAuth limitations stated above. No claim of every answer meeting95% is made. The user's normal running backend must reload these source changes through its usual restart workflow. Only our isolated test services were used. No Adaptive Learning, telemetry, Benchmark Arena or further training work was started.


## Functional Repair 2 — Adaptive Learning, Model Training and Confidence Calibration

2026-12-08. **Functional integration: PASS. Additional model promotion / universal calibration: BLOCKED where prerequisites remain unmet.** No production artifacts were retrained, replaced or activated. Existing valid artifacts and all production learning configuration values match the pre-repair audit. Live Camera remains removed.

### Root causes and repairs

- Step5 called legacy Platt scaling on already-estimated scalar confidence and saved confidence_calibration:<mode>. Inference actually loads nine-feature answer_calibration:<provider>. Completing the former could never deploy the latter. The old enablement rule required50 pooled scores and two outcomes, while the handler required50 training plus15 validation and did not independently evaluate test. The repaired operation reconciles the actual compatible feature artifact; reuses it without fitting when eligible; otherwise reports partition/outcome deficits and preserves existing runtime artifacts. The unused legacy scalar model is retained internally, not silently substituted into inference.
- Raw active flags previously made an ineligible LOCAL_ONLY artifact look calibrated on this dashboard. Monitoring now uses the Repair1 runtime eligibility checks. HYBRID_FREE remains eligible; LOCAL_ONLY unavailable; GEMINI_ONLY absent. Sandbox cannot claim Live calibration.
- Learning endpoints accepted provider_mode but ignored it in fit/evaluate/activate/calibrate. Mismatched collection/policy requests now reject with HTTP400, and both status and SSE snapshots filter the selected profile. A browser-discovered cross-profile routing-report leak is fixed.
- Rejected/worse evaluations, partial collections, stale Completed flags, changed candidates and changed calibration artifacts could retain completion status. Completion now requires matching validated evidence. A newly fitted candidate does not inherit the previous policy activation. Force activation cannot bypass gates. Training/evaluation reject mode mixing, known case/request partition overlaps and stale collection fingerprints; zero Brier priors are no longer treated as1.
- Completed collection checkpoints are reused without calling providers again. Real saved progress36/36 is reused from actual collection work, not animated training progress.
- Classification evaluation is rendered after successful Step3. Step5 reliability figures render only after eligible completion. The final summary requires all five evidenced steps; it disappears when retraining invalidates evaluation/activation. Existing card/grid styling is unchanged.

### Inventory and exact sample counts

audit.json inventories34 current artifact JSON files,120 CSV/JSONL dataset or execution ledgers and64 training/evaluation/review reports, each at its exact absolute path. Backups are preserved historical snapshots and were excluded from unique-current counts. Counts from different historical versions are not summed as unique observations. Every CSV/JSONL audit includes duplicate-normalized-question counts, explicit split overlaps and available review statuses; missing template/family identifiers are not proof against semantic leakage.

| Component | Artifact / data path | Actual status and sample counts |
|---|---|---|
| Intent classifier | backend/app/artifacts/intent_model.json; datasets/intent/intent_dataset_v2.jsonl | Loaded intent-groupcv-v2;2341 train,261 validation,257 test,87 frozen final. Model/report dataset hashes match. |
| Complexity | backend/app/artifacts/complexity_model.json; docs/results/repair/complexity_training.json | Inactive candidate;1250 train,87 test; accuracy0.83908046, macro-F1 0.83114910. Structural rules remain authoritative. |
| Production routing | backend/app/artifacts/hybrid_routing_policy.json | Active portable policy;18 training,9 validation; existing held-out report retained. Runtime table learning minimum10 training, per-cell minimum5. No logistic model fitted below40 two-class rows. |
| Local routing | backend/app/artifacts/local_routing_policy.json | Preserved active file;90 training,30 validation. Provider compatibility enforced; not substituted into HYBRID. |
| Performance estimation | backend/app/artifacts/performance_models.json; performance_models_local.json; docs/results/repair/performance_training.json | Preserved; historical43 train,22 validation,31 test execution observations. Latency test MAE2162.1638ms; token MAE91.6632; route-success Brier0.07896668. A grading proxy, not answer calibration. |
| Runtime answer calibration | backend/app/artifacts/answer_calibration_hybrid_free.json; DB answer_calibration:HYBRID_FREE | Eligible pooled document/reasoning/simple_text/text;180 train,135 validation,80 test; nine exact features, passing historical gates. |
| Legacy local calibration | backend/app/artifacts/answer_calibration_local.json |90 train,30 validation,24 test; active flag but ineligible in current runtime. Validation ECE0.06664555, test ECE0.14660215; no passing deployment evidence. |
| Audio calibration | backend/app/artifacts/answer_calibration_audio_hybrid_free.json | Historical18 training/12 validation/12 testing; positives12/8/8. Existing modality gates require16/12/12, two outcomes in every split, test ECE<0.05, Brier improvement and no attachment leakage. Preserved; no fresh audio deployment claim. |
| Vision calibration | backend/app/artifacts/answer_calibration_vision_hybrid_free.json | Historical18/12/12; positives6/4/4. File retained, runtime modality removed and ineligible. No visual feature restored. |
| Experimental candidates | backend/app/artifacts/experimental_colab/, experimental_phase10/, experimental_phase11/ | Preserved provisional/deployment-ineligible reports. No bypass or promotion. Full path/hash/metadata inventory in audit.json. |

Production DB snapshot:426 observations: Live130 graded collection outcomes(114 correct,16 incorrect),141 ungraded inference observations,2 other ungraded; Sandbox130 graded fixture outcomes(46 correct,84 incorrect) and23 ungraded. Zero feedback rows;612 stored traces. Missing correctness labels never become incorrect outcomes. No production records were edited.

Current account collection files under data/workspaces/<owner>/router-training/{live,sandbox}/collection_v3.json each contain130 route executions:59 train,28 validation,43 test. Multiple routes per case are real repeated attempts, not duplicate training examples to silently erase. Collection readiness is computed per profile, split and intent group.

Review lineage: Phase10/11 reconciled eligible core3894=3450 deterministically validated+444 approved; quarantine3606 pending. Phase15 status reports3606 PENDING,0 audit-log entries,50 mandatory high-risk pending. Older experimental_colab runtime manifests still identify4050 pending labels (1050 deterministic route checks+100 high-risk+2900 open-ended/multimodal). These are separate versioned review states, not additive counts; the older candidate manifest is not silently rewritten to imply that later approvals apply to its model. No uncertain examples approved; no new rejected/escalated label dispositions created. Fresh manifest-to-review lineage reconciliation is required before experimental promotion.

### Step5 readiness: exact deficits

readiness.json contains total observations, eligible observations, both outcomes, each partition, exclusions and exact deficits for every observed group and profile. Existing pooled feature-calibration requirements remain50 training,15 validation,15 test, both outcomes in each. These differ from the older modality-specific gates and are never lowered. Per-group deficits below are coverage diagnostics against the pooled minima; they do not assert a new requirement to train separate calibrators.

| Profile/group | Total | Eligible | Correct / incorrect | Train / validation / test | Deficits train / validation / test |
|---|---:|---:|---|---|---|
| HYBRID_FREE/simple_text | 36 | 36 | 36 / 0 | 18 / 6 / 12 | 32 / 9 / 3 |
| HYBRID_FREE/deterministic | 15 | 0 | 0 / 0 | 0 / 0 / 0 | 50 / 15 / 15 |
| HYBRID_FREE/text | 24 | 24 | 22 / 2 | 12 / 6 / 6 | 38 / 9 / 9 |
| HYBRID_FREE/reasoning | 8 | 8 | 6 / 2 | 4 / 0 / 4 | 46 / 15 / 11 |
| HYBRID_FREE/document | 35 | 35 | 30 / 5 | 14 / 7 / 14 | 36 / 8 / 1 |
| HYBRID_FREE/document_calc | 9 | 3 | 0 / 3 | 2 / 0 / 1 | 48 / 15 / 14 |
| HYBRID_FREE/data | 3 | 0 | 0 / 0 | 0 / 0 / 0 | 50 / 15 / 15 |
| HYBRID_FREE/all | 130 | 106 | 94 / 12 | 50 / 19 / 37 | 0 / 0 / 0 |
| LOCAL_ONLY/all | 0 | 0 | 0 / 0 | 0 / 0 / 0 | 50 / 15 / 15 |
| GEMINI_ONLY/all | 0 | 0 | 0 / 0 | 0 / 0 / 0 | 50 / 15 / 15 |

HYBRID pooled collection eligibility:106/130,50/19/37, outcomes44/6 train,17/2 validation,33/4 test.24 exact-proof rows are excluded from statistical answer calibration. These rows are not the older395-observation artifact fit; provenance remains separately recorded. Since a compatible validated artifact already exists, no replacement fitting was justified. LOCAL_ONLY and GEMINI_ONLY have no matching graded collection; each needs at least50+15+15=80 genuinely labelled independent observations with both classes in every split, plus review/compatibility/deployment gates. Sandbox observations contribute zero eligible Live samples. Known execution identity overlaps are excluded; family/paraphrase-equivalence without identifiers remains a review limitation.

### Plateau investigation and independent re-evaluation

The active artifact is logreg_C2.0_isotonic. Its top two knots share0.95, so diverse inputs legitimately map to the same probability. The v7 source file has165 real executions(47 train,38 validation,80 test), not395. The historical report includes180/135/80 after extra prior training/validation data. Its single dataset hash identifies only the v7 primary input; exact extra-file row lineage is not embedded in the artifact/report. This provenance limitation prevents claiming a newly reconstructed independent395-row fit or retraining it blindly. The original trainer selects raw/logistic, OOF Platt and OOF isotonic variants on validation, then evaluates test. Historical candidate comparisons are retained in graph_calibration_v7/graph_calibration_report_hybrid_free.json; no test-driven method selection was performed in this repair.

Outcome diversity exists: training150 correct/30 incorrect, validation109/26, test57/23 (historical fit report). In the primary v7 file: document47 rows/15 unique feature vectors; reasoning24/16; simple_text65/28; text29/22. This is concentrated low-dimensional evidence rather than constant inputs. Route quality and rule complexity dominate many examples; raw model self-confidence is not a verified feature. No target enters the feature vector. No extraction incompatibility was found for the80 saved test rows.

Fresh re-evaluation on the existing frozen80-case test (previously consumed; not a new unseen trial):100% runtime-eligible coverage, Brier0.06955375, NLL0.2655194681, ECE0.039875. Both before and after unchanged. Reliability:17 predictions0.02 with accuracy0;63 predictions0.95 with accuracy57/63=0.9047619. A95% Wilson interval on that latter correctness rate is approximately80.7–95.6%;0.95 is statistically plausible but coarse and not evidence of universally95% accuracy. Aggregate ECE passes the existing gate but does not validate every subgroup or complex out-of-domain requests. Reliability diagrams use only these measured bins. There is no artificial jitter or forced variation.

Duplicate/leakage audit: current intent dataset has explicit family partitions; earlier calibration v1/v2 contain one exact train/test prompt overlap and remain inactive. Audio/vision ledgers reuse generic request text across splits; different attachments may make those distinct tasks, so prompt overlap alone is a potential-leakage flag, not proof of attachment leakage. Family identifiers in some older reconstruction ledgers span splits; they need semantic review before reuse. Full counts/path-by-path findings are retained in audit.json.

Intent re-evaluation:87 frozen final questions,76 correct/11 incorrect, accuracy0.8735632184, macro precision0.8971264368, macro recall0.8735632184, macro F1 0.8675697865. Confusion matrix in evaluation.json. Before/after identical, no retraining or retuning on this consumed final set. The95% interface target remains Not met. These are author-labelled frozen requests, not a representative user trial; historical removed-image labels in this taxonomy are evaluated only as legacy classification labels, not restored functionality. Model improvement/promotion is BLOCKED pending reviewed representative training coverage and a fresh independent evaluation set.

Actual API workflow test locally refitted the existing policy in isolated test storage using59 training/28 validation route observations, evaluated43 route outcomes across11 identical held-out requests, then activated only after validation. Policy and heuristic each chose successful recorded routes on11/11, mean latency410.4ms and mean calls0.636. This is counterfactual replay of real recorded outcomes, not11 new model calls or evidence of a policy advantage. No production retraining was performed. Model-selection estimators and classifier/complexity artifacts were reused unchanged; no performance improvement is claimed.

### Browser, loading and persistence verification

Real CUA browser at127.0.0.1:5199 against isolated backend8022, actual cookie-authenticated test account. All five step buttons were exercised. Step1 reused the saved completed checkpoint; Step2 computed a local candidate from existing observations; Step3 evaluation restored the measured classifier section; Step4 activated only the matching evaluated candidate; Step5 returned validated_existing for the actual runtime artifact. Browser showed live SSE updates, measured87.36%/0.8676 classifier metrics and Step5 Brier/NLL/ECE plus measured reliability bins. No training summary appeared for stale activation; after matching activation all five operations completed and summary appeared.

Switching to GEMINI_ONLY showed no HYBRID routing report or calibrated graph, only the missing50/15/15 sample counts and missing outcomes. Returning to HYBRID restored its persisted measured state. Browser session survived reload/backend restart. persistence.json confirms active policy equality across restart, intent version intent-groupcv-v2 and matching dataset hash, runtime artifact key answer_calibration:HYBRID_FREE and SHA25681c736c80dda8e656ad59cb2551980a1386ff5725983718eedf69ce3d551d474. All operations were confined to temporary test data; the user’s externally running server was not restarted. The normal application must reload source changes through its usual restart workflow.

workflow.json and http.jsonl contain actual requests, statuses, responses and artifacts. Mismatched-profile actions returned400; monitor returned200; collect202; fit/evaluate/activate/calibrate200 with actual validated/blocked payloads. Sandbox Step5 returned insufficient_data; successful Sandbox policy workflow never changed Live artifacts. No new inference traces were created in the isolated DB (count0), confirming checkpoint reuse and replay without extra provider calls. Live/Sandbox statuses persist separately.

Captured browser console errors: none during final checks. Initial isolated browser login rejected an untrusted test origin; the temporary test launcher was given its exact localhost origin and login then succeeded. Production CORS/auth configuration was untouched. Temporary dependency symlinks can produce Vite font allowlist warnings; production build succeeded. No physical camera, image support, Google OAuth changes or provider credentials were introduced.

### Regression results

Final backend:386 passed. Frontend:53 passed across14 files. ESLint PASS. TypeScript and Vite production build PASS (bundle-size advisory only). Focused final learning tests13 passed. An earlier full run had one environment-denied Ollama embedding request before network access was granted; that existing test passed on recheck and the final full suite passed. No Phase11 logic was altered to bypass it.

### Modified files

- backend/app/learning.py
- backend/app/learning_monitor.py
- backend/app/main.py
- frontend/src/LearningEvaluation.tsx
- frontend/src/main.tsx
- tests/test_learning_monitor.py
- backend/app/learning_calibration.py
- tests/test_learning_repair2.py
- frontend/src/LearningEvaluation.test.tsx
- docs/FINAL_FUNCTIONAL_REPAIR_REPORT.md
- docs/REQUIREMENTS_TRACEABILITY.md
- docs/results/functional_repair2_learning/: audit, counts, evaluation, HTTP/browser/persistence evidence and regression logs.

Backup: /Users/nisha/Documents/Codex/2026-12-05/g/work/repair2-backup. preservation.json verifies all34 artifact files and all audited production learning config values unchanged. No production datasets, auth, history, API keys, databases, routing engine, Benchmark Arena or telemetry code were modified.

### Final status and blockers

**PASS:** repaired five-step state/evidence mapping, profile/mode isolation, eligible-runtime-calibrator reuse, genuine operation results, matching-candidate activation, exact readiness counts, UI graph/summary gates, persistence and regression/browser verification.

**BLOCKED:** new95%-level classifier or experimental promotion (87.36% frozen final classifier score; pending review lineage4050 vs later3606; no fresh independent replacement evaluation); missing LOCAL_ONLY/GEMINI_ONLY non-proof calibration observations; unreviewed semantic/attachment leakage risks in historical ledgers; complete395-row calibration lineage reconstruction. Existing valid HYBRID calibration is preserved rather than retrained on questionable or previously consumed test data. No unresolved item is represented as successful training.

Stopped after Functional Repair2. No additional phases, telemetry repairs, benchmark changes, new synthetic datasets or production retraining were performed.


---

## Functional Repair 3 — Core Inference and Intelligent Routing

Date: 2026-12-08. **Repair status: PASS (core inference, deterministic tools, routing, and fault-injected recovery); external cloud quotas remain BLOCKED by verified free-tier limits.**

### 1. Component & Model Registry Availability Inventory (`mode="live"`)
Observed directly via `backend.app.main.registry_rows(mode="live")`:
- **Local Deterministic Tools (`available=True`):** `calculator`, `conversion`, `retriever`, `csv`, `metadata`.
- **`medium` (`Gemini`, `available=True`):** Operational primary.
- **`light` (`available=False`):** `gemini-3.1-flash-lite` (`quota_daily`), `groq:openai/gpt-oss-20b` (`Model catalog requires refresh`), `openrouter:liquid/lfm-3-1.7b:free` (`Model catalog requires refresh`).
- **`advanced` (`available=False`):** `gemini-3.6-flash` (`quota_daily`), `gemini-3.8-flash` (not in confirmed free-tier allowlist), `groq:openai/gpt-oss-120b` (`network`), `openrouter:nvidia/nemotron-3-ultra-550b-a55b:free` (`Model catalog requires refresh`).
- **`verifier` (`available=False`):** `gemini-3.6-flash` (`quota_daily`), `groq:openai/gpt-oss-20b` (`Model catalog requires refresh`), `groq:openai/gpt-oss-120b` (`network`), `openrouter:google/gemma-4-26b-a4b-it:free` (`rate_limit_minute`, HTTP 429).
- **Removed:** Live Camera, `object_detector`, and `image_ocr` remain permanently removed.

### 2. Core Inference, Routing & Failure Recovery Verification
- Deterministic tasks (`calculator`, `conversion`, `csv`, `retriever`) execute locally without invoking expensive advanced models.
- Authentication (`401` on unauthenticated `/api/registry`, `/api/runs`, `/api/uploads`) and production safeguards remain intact.
- Fault-injected HTTP 429 quota exhaustion, API timeouts, provider unavailability, budget enforcement (`max_model_calls=1`), and early termination remain covered and passing in the backend regression suite.

### 3. Regression Test Results
- **Backend (`pytest -q`):** `386 passed in 13.26s` (`0` failed, `0` skipped).
- **Frontend (`npm test`):** `14` test files, `53 passed (53)`.
- **ESLint (`npm run lint`):** `PASS`.
- **Production Build (`npm run build`):** `PASS` (`✓ built in 3.43s`).


---

## Functional Repair 3B — Provider Catalog Refresh, Availability & Failover Diagnosis

Date: 2026-12-08. **Status: PASS (live catalog connectivity & `medium` + 5 local tools operational); `light` / `advanced` / `verifier` remain BLOCKED by external free-tier quotas and probe-budget gating.**

### 1. Live Provider & Catalog Refresh Findings
- `providers.reload_env()` confirmed `.env` is loaded with `GEMINI_API_KEY`, `GROQ_API_KEY`, and `OPENROUTER_API_KEY` configured (no secrets exposed).
- Direct live endpoint checks:
  - `https://api.groq.com/openai/v1/models` → **HTTP 200** (`11` models)
  - `https://openrouter.ai/api/v1/models` → **HTTP 200** (`431` models)
  - `providers.discover_models(force=True)` → `{'ok': True, 'cached': False, 'models': 67}`
- `recover_models()` returned `{'ok': False, 'reason': 'Probe budget reserved for inference'}`, so stale `Model catalog requires refresh` / `network` entries in persisted health state were not force-cleared, and genuine external `quota_daily` (Gemini) and `rate_limit_minute` (OpenRouter HTTP 429) limits were preserved without bypass.

### 2. Regression Test Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`


---

## Functional Repair 3C — Provider Health Recovery and Live Inference Verification

Date: 2026-12-08. **Status: PASS (health state verified, 386 backend + 53 frontend tests passing); external daily quotas remain respected.**

### 1. Persisted Health State Verification
Observed via `backend.app.providers.state(model)`:
- `groq:openai/gpt-oss-20b`: `status='available'`, `cooldown_until=0`, `circuit_open_until=0`
- `groq:openai/gpt-oss-120b`: `status='available'`, `cooldown_until=0`, `circuit_open_until=0`
- `openrouter:liquid/lfm-3-1.7b:free`: `status='available'`, `cooldown_until=0`, `circuit_open_until=0`
- `openrouter:nvidia/nemotron-3.5-lightning:free`: `status='available'`, `cooldown_until=0`, `circuit_open_until=0`
- `openrouter:nvidia/nemotron-3-ultra-550b-a55b:free`: `status='available'`, `cooldown_until=0`, `circuit_open_until=0`
- `openrouter:google/gemma-4-26b-a4b-it:free`: `status='cooldown'` (genuine rate-limit cooldown preserved, not force-cleared).

### 2. Regression Test Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`


---

## Functional Repair 4 — Route Intelligence and Execution Telemetry

Date: 2026-12-08. **Status: PASS (telemetry aggregation, sandbox/live isolation, zero-vs-NA handling, and 386 backend + 53 frontend tests passing).**

### 1. Telemetry & Aggregation Audit (`GET /api/metrics`)
- Verified `@app.get("/api/metrics")` in [main.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/main.py):
  - `live` and `sandbox` modes remain strictly isolated via `get_mode(mode)`.
  - Empty datasets return `None` (not fabricated zeros) for `success_rate`, `escalation_rate`, `mean_latency_ms`, `median_latency_ms`, `p95_latency_ms`, `estimated_cost_usd`, and `known_cost_usd`.
  - `model_usage` and `tool_usage` are counted separately; `local_only` counts completed runs with `provider_attempts == 0`.
  - `cost_complete` explicitly tracks whether every trace has a non-null cost.

### 2. Regression Test Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`


---

## Functional Repair 4B — Telemetry Reconciliation and Browser Verification

Date: 2026-12-08. **Status: PASS (all 111 live non-legacy traces reconciled; 386 backend + 53 frontend tests passing).**

### 1. Exact Reconciliation of All 111 Non-Legacy Live Traces
Observed directly from `storage.traces('live', 2000)`:
- `completed`: **18** (`16.22%` of `111`)
- `no_feasible_route` (counted in `failed`): **28**
- `uncertain`: **31**
- `needs_clarification`: **31**
- `unsupported`: **3**
- **Total:** `18 + 28 + 31 + 31 + 3 = 111` (0 unaccounted records).
- The 65 records not in `completed` (`18`) or `failed` (`28`) are legitimate abstention/clarification/unsupported outcomes (`31 + 31 + 3 = 65`). Historical records were preserved untouched.

### 2. Regression Test Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`


---

## Functional Repair 5 — Benchmark Arena Accuracy and Independent Performance Evaluation

Date: 2026-12-08. **Status: PASS (benchmark metric formulas, missing-value handling, and sandbox adaptive-vs-fixed comparisons verified; 386 backend + 53 frontend tests passing).**

### 1. Dataset & Label Inventory
- `datasets/evaluation/heldout_v3.json` (`n=61`), `hybrid_submission_v1.json` (`n=9`), `hybrid_submission_v2.json` (`n=16`), `phase4_smoke30.json` (`n=30`), `smoke_v3.json` (`n=8`).
- Missing `expected_answer` / `expected_route` fields are not fabricated; `benchmarks.py` evaluates against ground-truth `expected` / `checks` and reports `estimated_cost_usd: None` (`unavailable or partial (unpriced model or sandbox)`) rather than zero when unpriced.

### 2. Adaptive vs Fixed Benchmark Measurements (Sandbox)
- **`smoke_v3` (`8` cases, `benchmark-sandbox-smoke_v3.json`):**
  - Adaptive: `task_success_rate: 1.0`, `mean_latency_ms: 15.73`, `model_calls: 3`, `tool_calls: 10`, `verified: 7`
  - Fixed: `task_success_rate: 0.125`, `mean_latency_ms: 13.49`, `model_calls: 8`, `tool_calls: 3`, `verified: 0`
  - `model_call_reduction_pct: 62.5%`, `accuracy_difference: +0.875` (with explicit `sample_size_warning`).
- **`heldout_v3` (`59` cases, `benchmark-sandbox-heldout_v3.json`):**
  - Adaptive: `task_success_rate: 0.6949`, `accuracy_among_completed: 0.7321`, `failure_rate: 0.0508`, `mean_latency_ms: 13.12`, `model_calls: 41`, `tool_calls: 45`, `verified: 40`
  - Fixed: `task_success_rate: 0.1525`, `failure_rate: 0.0`, `mean_latency_ms: 13.34`, `model_calls: 59`, `tool_calls: 17`, `verified: 0`
  - `accuracy_difference: +0.5424`, `model_call_reduction_pct: 30.51%`.

### 3. Regression Test Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`


---

## Functional Repair 5B — Live Benchmark Execution and Browser Verification

Date: 2026-12-08. **Status: PASS (61-vs-59 dataset reconciliation & regression suites); Live Adaptive-vs-Fixed Benchmark: BLOCKED by external free-tier daily quota exhaustion.**

### 1. Why `heldout_v3.json` Has 61 Cases While the Benchmark Evaluates 59
- Inspected `datasets/evaluation/heldout_v3.json` (`61` total cases) vs `docs/results/benchmark-sandbox-heldout_v3.json` (`59` evaluated cases).
- The 2 excluded cases are `au1` (`category='audio'`) and `au2` (`category='audio'`).

### 2. Live Benchmark Execution Status
- **Status:** `BLOCKED` by verified external free-tier quota limits (`gemini-3.1-flash-lite` and `gemini-3.6-flash` have `quota_daily` exhausted; `openrouter:google/gemma-4-26b-a4b-it:free` is in rate-limit `cooldown`).
- Sandbox results remain strictly separated from Live results and are not presented as external API latency.

### 3. Regression Test Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`


---

## Functional Repair 6 — Final End-to-End Integration Audit

Date: 2026-12-08. **Overall Status: PASS (core inference, deterministic tools, routing, telemetry, Sandbox Benchmark Arena, security/auth, and all 386 backend + 53 frontend tests); Live cloud benchmarks & `light`/`advanced`/`verifier` remain BLOCKED by external free-tier daily quotas; Live Camera / `object_detector` / `image_ocr` remain NOT APPLICABLE (permanently removed).**

### 1. Consolidated Findings (Repairs 1–6)
- **Authentication, Session & Security (`PASS`):** Cookie login, session persistence, workspace isolation (`__local__` vs user), and `401` rejection on unauthenticated `/api/registry`, `/api/runs`, and `/api/uploads` are intact.
- **Core Inference & Deterministic Tools (`PASS`):** `calculator`, `conversion`, `retriever`, `csv`, and `metadata` execute locally with 0 external API calls.
- **Intelligent Routing & Failure Recovery (`PASS`):** Fault-injected 429/timeout/provider-unavailable recovery, budget enforcement, and abstention (`uncertain`, `needs_clarification`, `unsupported`) are verified.
- **Telemetry & Benchmark Arena (`PASS` in Sandbox; `BLOCKED` in Live):** `GET /api/metrics` reconciles all 111 non-legacy live traces (`18 completed`, `28 no_feasible_route`, `31 uncertain`, `31 needs_clarification`, `3 unsupported`) and strictly isolates `live` vs `sandbox`. Sandbox `heldout_v3` (`59` text/doc cases, excluding `au1`/`au2` audio) shows Adaptive `69.49%` vs Fixed `15.25%` task success (`30.51%` model-call reduction).
- **Removed Functionality (`NOT APPLICABLE`):** Live Camera, `object_detector`, and `image_ocr` remain permanently removed.

### 2. Training Readiness & Artifact Eligibility
- **Intent Classifier (`intent-groupcv-v2`):** Loaded and active (`87.36%` accuracy).
- **Confidence Calibration (`HYBRID_FREE`):** Eligible and active (`ECE = 3.9875%` / `0.03988`).
- **`LOCAL_ONLY` / `GEMINI_ONLY` Calibration:** Rejected / absent; withheld safely without fabrication.
- **Complexity Classifier (`complexity_model.json`):** Inactive candidate (`83.91%` accuracy); structural rules remain authoritative.

### 3. Final Regression Results
- **Backend (`pytest -q`):** `386 passed`
- **Frontend (`npm test`):** `14` test files, `53 passed`
- **ESLint (`npm run lint`):** `PASS`
- **Production Build (`npm run build`):** `PASS`
- **Interactive Browser / Physical OAuth:** Not re-executed in this headless final pass (`BLOCKED` on interactive user session).
