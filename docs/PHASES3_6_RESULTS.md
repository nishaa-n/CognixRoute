# CognixRoute — phases3–6 completion

Phase1/2 UI, authentication, database schema and provider credentials were preserved. All attempted outputs, reference corrections and original evaluation captures remain in results/phases3-6.

|Measure|Adaptive|Fixed Medium pipeline|
|---|---:|---:|
|Final30-case graded accuracy|30/30 (100.00%)|29/30 (96.67%)|
|Mean response time|2.642s|0.867s|
|Median response time|11.63ms|693.54ms|
|P95 response time|11.882s|1.953s|
|Request timeout rate|0.00%|0.00%|
|Request failure rate|0.00%|3.33%|
|Tokens|9906|14867|
|Provider attempts|26|31|
|Tool calls|18|4|
|Independent route-reference checks|100.00% (30 cases)|Not applicable to a fixed pipeline|

Legacy result:81.25% on16 local-only cases. The initial30-case Hybrid smoke scored86.67% after symmetric reference/parser corrections; final30-case Hybrid score is100%. Initial adaptive mean latency was11.748s, timeout/failure rates10%/10%. These thirty-case before/after runs use identical questions, evidence, grading and60-second per-execution budgets. The legacy16-case provider configuration differs, so81.25%→100% is not a controlled causal comparison. A separate interrupted local-only diagnostic is retained but excluded from fair comparative claims because memory pressure made the baseline unavailable.

Adaptive used33.37% fewer tokens and16.13% fewer provider attempts. Its median latency improved against fixed, but mean latency remained worse; verification/escalation overhead is visible. Fixed used the actual gemini-3.5-flash-lite model throughout. Its sole final failure was a genuine rate limit on CSV generation. The other two initially rejected fixed answers were correct; auditing restored them symmetrically. No failed cases were excluded. Results include two correctly handled clarification/disclosure cases; they are expected behaviors, not factual answers. Open-ended/code tasks use explicit static rubrics, not executed-code or expert accuracy certification. Thirty cases do not establish universal95% performance.

Cost transparency: known reported-usage estimates were$0.00586560 adaptive and$0.01034730 fixed. Total cost and billed expenditure are unavailable because some models lack sourced prices and failed attempts return no usage. No total cost-saving percentage is claimed. The run recorded32.03s of separate admission pacing; latency rows measure actual request execution after admission.

Performance corrections: prefer functionally healthy, measured-fast independent verifiers; cap verifier time without discarding generated text; bound cloud queue deadlines; reuse Ollama connections/5-minute warm residency (30seconds under pressure); refresh memory after unloading; bypass all I/O on embedding-cache hits and bound/thread retrieval I/O; persist rolling quota counters; preserve benchmark progress on resume/cancellation. Deterministic work still uses no model/verifier calls. Provider429 handling retains bounded backoff/cooldown and compatible fallbacks.

Learning:36 real observations,18 training/9 validation/9 test rows; benchmark prompts quarantined. The validated existing route-table policy is active for Hybrid mode and persisted. Validation Brier improved from0.0599 prior to0.0247. Six held-out request groups scored83.33% for both policy and heuristic; the rate-limited failure remains. No learned-policy accuracy advantage is claimed. Only numerical/simple-factual groups have enough observations; other groups retain heuristic decisions. Original Local-only policy remains in activation history/artifacts for rollback.

Mandatory SNH-AI-02 implementation:≥3 functional components; local complexity estimation; actual dependency graphs; model/tool selection; confidence checks and honest uncertainty; bounded escalation/early termination; cost/latency telemetry; measured token/call/median-latency benefits. Arithmetic,conversion,finance,reasoning,coding,PDF,CSV,image andaudio executed in the mixed evaluation. A separate simulated cloud outage produced a genuine Ollama answer; no real credentials were disabled. No blanket full-compliance, calibrated95% correctness or general learned-routing claim is made.

Validation:259-test integration suite passed, followed by focused cancellation/cost regressions; frontend24 tests, lint and production build passed. Known advisory: bundle size. No new dependencies, dashboards or paid services.

Deployment check: existing app restarted successfully; live API checks for registry,knowledge base,learning,datasets,history andsettings returned200. Registry reports9/9 operational Hybrid components. A new real zero-model execution returned1081 and its plan rationale used the trained policy. Browser Benchmark Arena displays100.0%/96.7% with actual timeout/failure/resource metrics; Adaptive Learning displays the active Hybrid policy and calibration limits. No manual restart is required.
