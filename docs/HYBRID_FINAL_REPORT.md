# CognixRoute hybrid implementation and measured limitations

Evaluation date: 6 December 2026. All reported numbers below come from saved execution/training records. This is a substantial working implementation, with explicitly unmet targets; it is not a declaration of universal 95% accuracy.

## Implemented architecture

The existing application, dark navy interface, Gemini credentials, execution history, nine logical components and routing architecture are preserved. Provider modes are HYBRID_FREE, LOCAL_ONLY and GEMINI_ONLY. LOCAL_ONLY prohibits Gemini generation. Ollama providers expose real model identities, tokens, load/generation latency and known zero external API expenditure; local electricity/compute are not free. Gemini costs remain estimates rather than billing statements.

Apple M2/8 GB safeguards serialize local accelerator use across processes, unload other resident models, bound context/output/time, check available memory and support cancellation. No 9B model is downloaded. Light uses Gemma 3 1B, Medium uses Qwen 3.5 4B, Verifier uses Gemma 3 4B, vision uses Qwen 2.5 VL 3B. Advanced local candidates failed their functional checks and are deliberately inactive. HYBRID_FREE can use the existing Gemini Advanced provider; LOCAL_ONLY cannot claim all nine roles operational.

Local Nomic embeddings augment retrieval with a safe LSA fallback. CPU Whisper processes audio without a language-model restatement. Deterministic calculation, conversions, statistics, CSV and metadata remain independent of cloud credentials. Missing financial inputs trigger clarification, and unsupported live-data questions receive an explicit disclosure without wasting a model call. Focused document comparisons quote actual numeric source sentences with citations.

Confidence thresholds remain .95. Exact deterministic proof is labelled as a passed check, not a calibrated probability. General, document and multimodal answers without validated calibration remain uncertain. Re-verification can reuse the completed response rather than regenerate it. A failed or unavailable verifier does not turn an answer into a verified answer.

## Actual training and independent evaluation

| Target | Measured result | Deployment decision |
|---|---|---|
|Intent accuracy >95%|Existing champion 87.3563% on the authored 87-case audit; expanded candidate 86.2069%|Candidate rejected; champion preserved|
|Intent improvement|Candidate validation 87.7395%, champion 88.8889%|No claimed improvement|
|Complexity macro F1 >90%|New grouped CV 72.5926%; separate test 65.5556%|Candidate rejected|
|Learned local route selection|12 fresh numeric families/cases: learned 100%, heuristic 100%|Scoped policy activated; no gain over heuristic|
|Answer confidence|Fresh 24 execution outcomes: Brier .141304, ECE .146602|Calibrator limited to LOCAL_ONLY numerical domain|
|Accepted confidence ≥.95|0% coverage in that fresh test|No invented high-confidence acceptance rate|
|Deterministic supported operations|35,440 / 35,440 checks passed|Does not imply universal question accuracy|
|Retrieval Recall@5|100% on 18 existing labelled queries; MRR .95833|Small historical set, not a representative unseen 95% claim|
|Vision|One real four-bar chart: 120,180,90,210 read correctly|Functional example only|
|Audio|One real public JFK recording transcribed correctly, 1338.32 ms|Functional example only|

The collection retains all 204 outcomes: 90 training, 30 validation, 24 fresh final-test executions, and 60 previously consumed audit executions. Operation families are separated across final partitions. The initially case-split protocol is retained as an audit, not presented as independent evidence. Only training observations are eligible for operational learning. Benchmark ground truth and reference routing labels are never supplied to inference. Expanded intent training used grouped cross-validation and a separate calibration partition; the previously consumed final set is explicitly an audit, not newly unseen.

The route policy and confidence artifact are provider- and task-scoped. They do not establish trained general cloud routing, general factual correctness calibration or universal model/tool selection accuracy. Existing user policies are preserved; packaged validated artifacts load only when the corresponding slot is empty, with persistent bootstrap hashes and rollback support. Local performance estimates are limited to compatible tool routes after the Medium model change.

## Paired benchmark protocol

A frozen 16-case mixed dataset runs identical questions, documents, attachments and comparable budgets through adaptive routing and one fixed physical Gemma 3 4B pipeline. It covers factual, mathematical, financial, statistical, coding, document, image, audio, ambiguity, complex and high-risk cases. Evaluators include exact numeric checks and explicit rubric proxies; rubric passes are not expert-certified universal accuracy. Both pipeline failures remain in the denominator.

The first completed comparison scored 11/16 (68.75%) for both arms. Adaptive routing was slower: mean 20,209.41 ms versus 11,498.73 ms; it used 5,623 tokens / 17 model calls versus 2,608 / 14. Those regressions are retained, not hidden. Clarification, disclosure, document comparison and redundant verification were subsequently repaired. The final run is saved separately as benchmark_final.json; no failed initial run is replaced or relabelled.

Both local arms have zero external API expenditure, so a percentage API-cost saving is undefined. Do not describe it as 100% savings. Provider billing and remaining Gemini quota cannot be inferred from local execution.

## Reproduction and evidence

See HYBRID_SETUP.md for install/run/training commands, local_models.json for model roles and licences, and results/hybrid for raw training gates, role tests, retrieval, multimodal, end-to-end and paired benchmark evidence. The source archive excludes credentials, private runtime databases/history, model weights, virtual environments and node_modules. Local model downloads and optional audio dependencies must be installed separately.

Outstanding limits: intent and complexity targets remain unmet; representative answer accuracy must be read from the full paired results and is not guaranteed above 95%; a validated local Advanced model is unavailable on this tested configuration; general confidence calibration is unavailable. Existing Gemini credentials and provider quotas are preserved, with no purchases or paid services enabled.

## Final completed mixed comparison

The final 32-execution run scored adaptive **13/16 (81.25%)** versus fixed **14/16 (87.5%)**, with all failures counted. Adaptive mean latency13,758.30ms versus fixed15,072.98ms; matched-successful-case latency8,893.87ms versus5,482.94ms (adaptive62.21% slower). Adaptive used12 model calls versus16 (25% fewer), but4,000 tokens versus3,226. Neither arm meets95% accuracy. Lower average latency does not establish a win because different failures affect the averages. This16-case sample is not statistically reliable.

The run had already imported the pre-fix clarification implementation when that regression was repaired. Its failure remains in the paired result. A separate post-fix real execution now correctly requests principal/rate/duration with zero model calls; see clarification_retest.json. It is not substituted into the paired score. Final backend regression:218 passed; frontend24 passed, lint/build passed.

## Deployed application verification

After the user restarted the actual application, the API loaded the validated LOCAL_ONLY policy (90 training /30 validation observations) and its scoped confidence artifact. The actual registry reported9/9 operational Hybrid components and8/9 Local-only; Advanced remained explicitly unavailable locally. All nine component-test endpoints passed using genuine cached role executions and fresh deterministic self-tests, avoiding redundant cloud quota use. The actual Hybrid factual inference returned Tokyo through gemini-3.1-flash-lite in892ms, honestly uncertain without general confidence calibration. Local server probability inference returned2.8% with zero model calls; missing investment inputs produced a correct zero-call clarification. Browser checks confirmed the active artifacts, benchmark history/failures and390px header fit. Hybrid preference was restored. No additional restart is required.

## Source and test lookup

|Area|Implementation|Evidence|
|---|---|---|
|Provider isolation/fallback|providers.generate, local_provider.generate|tests/test_hybrid.py; deployed_components.json|
|Graph/budgets/termination|routing.plan, Execution.run/assess|deployed_inference.json; local_end_to_end.json|
|CPU audio / local vision|local_audio.transcribe; local_provider media path|local_audio.json; local_vision.json|
|Retrieval grounding|local_embeddings; evidence.compare_numeric_fields|retrieval_evaluation.json; document regression tests|
|Training gates|scripts/train_hybrid_intent.py, train_hybrid_complexity.py|intent/activation_gate.json; complexity reports|
|Learned route/confidence|scripts/fit_hybrid.py, answer_calibration.py, training_bootstrap.initialize|learning/; deployed_verification.json|
|Performance estimates|performance.py / scripts/train_performance.py|performance_training.json; compatible local tool-only scope|
|Paired evaluation|benchmarks.run/grade|benchmark_final.json; clarification_retest.json|
|UI modes/telemetry|frontend/src/main.tsx; RouteIntelligence.tsx|Actual running desktop/mobile browser checks;24 frontend tests|

Provider checkpoints are time-bounded observations, not a guarantee of future free quota. The deployment retains secure existing Gemini configuration. Advanced primary and Verifier operational fallback are distinct underlying models; Light may share the Verifier fallback quota, reflected in the registry.
