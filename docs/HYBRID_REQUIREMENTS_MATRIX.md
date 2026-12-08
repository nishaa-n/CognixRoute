# SpectoV official requirement matrix — pre-implementation audit

Source: four user-supplied official screenshots. Illustrative 120 ms / 600 ms / 2.5 s examples are not guaranteed performance requirements. Clipped screenshot text is not invented. Numerical 95% targets, nine roles, hybrid providers and training requirements are additional user engineering targets.

| ID | Official requirement | Existing implementation | Correction / missing functionality | Validation / acceptance |
|---|---|---|---|---|
|O1|Dynamic choice of model|routing.py model_for/plan|Extend provider choices; preserve tools|Live local/cloud graph tests|
|O2|Decide whether retrieval is needed|intent.py / storage.retrieve|Local semantic embeddings and evaluate|Document heldout Recall@5|
|O3|Decide vision/audio processing|attachment modality routing|Add measured local paths|Actual image/audio inputs|
|O4|Select external computational tools|deterministic graph nodes|Preserve and rerun numeric suite|Local-only zero-cloud tests|
|O5|Decide independent verification|verifier_model / execution assess|Provider-aware independence and strict threshold|Disagreement/actual verifier trace|
|O6|Allocate computational budget|schemas.Budget / reserve_model|Local context, memory, token/time accounting|Budget and OOM tests|
|O7|Determine termination|Execution state machine|Remove simple-request threshold bypass|Below-target honest termination|
|O8|Required dynamic architecture|classify → plan → execute → assess → escalation|Hybrid nodes preserve dependencies|Actual graph traces|
|O9|At least three functioning components|Nine logical components|Preserve roles with providers|Nine functional tests|
|O10|Confidence estimation|Heuristic + inactive calibrator|Train and gate calibration; label evidence status|Brier/ECE/coverage independent splits|
|O11|Cost and latency tracking|provider actual usage / trace|Record local zero API expenditure + load time|Actual tokens/load/duration records|
|O12|Automatic escalation|bounded replanning|Local/cloud compatible alternatives|Failure, low confidence and budget tests|
|O13|Measured improvement over fixed pipeline|Benchmark Arena paired arms|Functioning identical-input local baseline|Report every success/failure and regression|

## Additional engineering targets (separate from official requirements)

E1 Hybrid/local-only/Gemini-only providers; E2 hardware-aware Ollama and offline tools; E3 independently trained intent ≥95%; E4 complexity ≥90% macro F1; E5 trained routing policy active only after validation; E6 calibrated confidence with separate partitions and default threshold .95; E7 Recall@5 ≥95%; E8 real multimodal processing; E9 identical-input representative paired benchmark; E10 full regressions; E11 comprehensive evidence and clean archive. Targets are not achieved by declaration. Final statuses and limitations will be recorded from actual execution.

## Final evidence status

| Requirement | Status | Evidence / limit |
|---|---|---|
|O1–O4 dynamic model, retrieval, modality and tool decisions|PASS implementation; limited functional coverage|Actual local end-to-end traces, regression suite, multimodal files|
|O5 independent verification|PARTIAL|Local Verifier passed; uncalibrated responses remain uncertain; local Advanced rejected|
|O6 budget allocation|PASS implementation|Token/time/call/context/memory limits and regression checks; not arbitrary OOM immunity|
|O7–O8 termination and computational graphs|PASS implementation|.95 gate, honest uncertainty, explicit clarification/disclosure, actual dependencies|
|O9 at least three components|PASS locally|Eight local logical roles; nine requires working Gemini Advanced|
|O10 confidence estimation|PARTIAL|Trained limited numerical calibration; no general correctness probability|
|O11 cost/latency tracking|PASS|Actual tokens, provider/load times; API estimates versus known local zero separated|
|O12 escalation|PASS implementation|Bounded fallback and independent verification; failed paths remain recorded|
|O13 measured advantage over fixed pipeline|NOT ESTABLISHED by initial mixed run|Both 11/16; adaptive slower. Final run recorded separately, including failures|
|E1–E2 hybrid modes / hardware awareness|PASS implementation|Mode isolation, real Ollama roles, serialized memory admission|
|E3 intent >95%|FAIL target|Champion87.36%; candidate rejected|
|E4 complexity >90% macroF1|FAIL target|Candidate65.56% final macroF1; rejected|
|E5 validated learned routing|PARTIAL|Active LOCAL_ONLY numerical scope; ties heuristic on fresh cases|
|E6 confidence training|PARTIAL|Independent family partitions, Brier/ECE reported; zero coverage at.95|
|E7 retrieval >95%|PARTIAL|18 historical queries Recall5=100%; unseen representative target unproven|
|E8 multimodal|PASS functional examples|Real chart and public speech; broad accuracy unproven|
|E9 representative final accuracy >95%|FAIL initial comparison; no universal guarantee|Every paired row retained and clearly scoped evaluator|
|E10 regressions|PASS deployed smoke passed|217 backend /24 frontend; additional credential-isolation regression|
|E11 report/archive|Implementation report and reproducible source archive|See HYBRID_FINAL_REPORT.md and HYBRID_SETUP.md|

The 25 numbered user sections are cross-cutting: hardware/setup/models/providers map to E1–E2; estimator/data/training to E3–E5; calibration/escalation/stopping to O5–O7/E6; retrieval and multimodal to O2–O3/E7–E8; evaluation/latency/cost to O11/O13/E9; UI/persistence/packaging map to E10–E11. No unmet accuracy target is converted into an implementation PASS.

## All 25 user sections

|Section|Status|Source/evidence or remaining limitation|
|---|---|---|
|1 Mandatory official requirements|PARTIAL|O1–O13 matrix; comparative advantage and broad calibration remain unproven|
|2 Free hybrid architecture|PASS implementation|providers.py, local_provider.py; no paid service added|
|3 Provider abstraction/modes|PASS|providers ContextVars; LOCAL_ONLY isolation regressions|
|4 macOS hardware-aware inference|PASS bounded implementation|local_scheduler.py, local_hardware.py, hardware.json|
|5 Repository audit|PASS|Pre-implementation matrix and historical artifact audit|
|6 Intent training|FAIL accuracy target|train_hybrid_intent.py; candidate gate rejected|
|7 Complexity training|FAIL macro-F1 target|train_hybrid_complexity.py; rejected candidate|
|8 Routing-policy training|PARTIAL|fit_hybrid.py; active numerical LOCAL_ONLY scope, not general hybrid learned policy|
|9 Confidence calibration|PARTIAL|answer_calibration.py; limited task scope, zero .95 coverage|
|10 Verification/escalation/termination|PASS implementation|Execution.assess/run; strict threshold, reusable verification response|
|11 Dynamic graphs|PASS implementation|routing.plan and real end-to-end graph traces|
|12 Factual accuracy/retrieval|PARTIAL|Nomic + LSA, 18 historical queries; broad unseen target unproven|
|13 Deterministic accuracy|PASS measured suite|35,440 successful checks; no universal parser claim|
|14 Local multimodal|PASS functional examples|local_audio.py, local vision; one public recording and chart|
|15 Registry/availability|PARTIAL|Actual local role checks; local Advanced unavailable, hybrid depends on provider|
|16 Budget optimization|PASS implementation|Budget/memory/context/call/time constraints; benchmark regressions preserved|
|17 Frontend telemetry|PASS implementation|Actual provider/model/load/token fields; missing calibration explicit|
|18 Response formatting/UX|PASS preserved implementation|Existing renderer/math/tables/code and dark theme retained|
|19 Real benchmarks|PARTIAL|16 mixed paired cases, fixed physical model; >95% target unmet|
|20 Regression/end-to-end|PASS tests; deployed smoke passed|217 full backend, 17 focused,24 frontend; real local inputs|
|21 Execute training workflow|PARTIAL|All six training/evaluation stages executed; scoped artifacts active, poor candidates rejected|
|22 Comprehensive report|PASS documentation|HYBRID_FINAL_REPORT.md plus raw result files and this matrix|
|23 Engineering targets|PARTIAL / FAIL numerical targets|Measured misses explicitly listed; no fabricated success|
|24 Security/archive|PASS prepared source packaging|No env secrets, runtime DB, weights, dependencies or caches|
|25 Execution order|PARTIAL|Audit→implementation→training→evaluation completed; no claim all targets achieved|
