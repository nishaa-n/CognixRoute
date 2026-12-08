# CognixRoute — local-first architecture upgrade

Cognitive Intelligence and Execution. Self-Optimizing Adaptive AI Inference Architecture.

## Runtime implementation and requirement traceability

| Request section | Existing implementation retained / correction | Execution evidence |
|---|---|---|
|1 Runtime architecture|Execution._run → intent.classify → routing.plan → dependency-aware run_graph → assess/recovery → storage observations. Existing classifier artifacts, scoped learned policy and calibrated artifacts retained.|tests/test_engine.py; tests/test_hybrid.py; actual traces in results/local-first-integration.json|
|2 Local-first computation|Safe AST mathematics, symbolic algebra, finance, statistics, unit conversion, CSV/metadata/retrieval retained. New local_operations calendar/literal-text handlers execute through Calculator without adding registry components.|tests/test_local_operations.py; results/local-first-smoke.json; 35,440 independently referenced numerical checks|
|3 Intent/complexity|Existing rule/classifier/context/risk combination retained. Explicit local date/text patterns precede compound splitting so ISO dates and quoted “and” text are not split incorrectly. Programming commands plus multiple concurrency/distribution constraints now identify complex coding.|Complex coding sandbox routing test; focused local-operation tests; new real coding retest saved separately|
|4 Nine components/providers|Existing Gemini/Ollama mappings, credentials, provider modes and registry retained. Ollama discovery now samples architecture, processor and physical memory and limits eligible weights to the smaller of the configured cap or half detected RAM. Sequential loading and actual free-memory guards remain.|local_hardware.sample; local_provider.refresh/generate; tests/test_hybrid.py; prior measured hardware evidence|
|5 Dynamic graphs|Existing local parse→compute→verify→compose, retrieval pipelines, media paths, independent parallel tools, response reuse for verification, bounded conditional replanning and dependency validation remain active.|test_multi_tool_parallel, test_dag_validation, actual per-case graph traces|
|6 Routing demonstrations|Arithmetic, science, algebra, percentages, interest/EMI, statistics, conversion, date/text and CSV run locally. Factual/PDF/vision/audio execute their actual compatible paths. Complex coding prefers an operational Advanced role; unavailable Advanced falls back to other feasible pathways rather than claiming it ran.|17-case actual functional run, including all failures/uncertainty; programming retest; injected quota/fallback regressions|
|7 Confidence/verification|Task-specific independent checks retained. Ambiguous dates/text request local clarification. Removed the remaining hardcoded .99 on the undefined-operation path: it now reports a domain proof without numerical correctness probability. General generative answers remain uncertain without supported calibration.|Domain-check regression, tampering tests, raw verification/escalation traces|
|8 Profiles/budgets|Existing Auto/Economy/Speed/Accuracy/Custom weights and enforcement retained. All five profiles keep supported literal-text work on a zero-model path. Complexity/capability requirements still constrain eligible routes.|test_profiles_preserve_zero_model_local_path, existing profile/model-call/time/cost enforcement tests|
|9 Simplified telemetry|Existing Route Intelligence stays intact and uses real traces. New capability labels flow through the existing human-readable formatter. Registry lists all supported operations inside its fixed-height scroll region.|24 frontend tests; actual running UI smoke check after restart|

## Supported new local syntax

- `How many days between 2024-02-28 and 2024-03-01?` → `2 days`.
- `What date is 3 days after 2024-02-28?` → `2024-03-02`.
- `What day of the week is 2026-12-06?` → `Sunday`.
- `How many hours between 2026-01-01T12:00+05:30 and 2026-01-01T08:00Z?` → `1.5 hours`.
- `Count words: alpha beta gamma`, `Count characters: café 🧠`, `Count lines: ...`.
- `Uppercase: Straße`, `Lowercase: HELLO`, `Sort lines: ...`, `Remove duplicate lines: ...`.

Literal text can follow a colon, appear inside quotes or use a fenced block. Word counting uses whitespace separation; characters mean Unicode code points including whitespace; line processing uses Unicode splitlines. Sorting is case-sensitive Unicode ordering; deduplication preserves first occurrence. No supplied text becomes executable code. Calendar differences are signed end-minus-start; offsets are explicit fixed UTC offsets, not geographic daylight-saving rules. Ambiguous slash dates, invalid dates, fractional-second timestamps and missing sub-day times require clarification. Relative “today”, business calendars, month/year offsets and named-zone DST are not silently guessed. These are bounded supported operations, not a universal natural-language parser.

## Actual validation and limitations

Backend:246 passed. Frontend:24 passed, lint/build passed (existing bundle-size advisory). Numerical suite:35,440/35,440 passed. New zero-model smoke:12/12. The mixed17-case functional run retains all attempts:16 literal expected-fragment checks matched; complex coding was deliberately ungraded and initially truncated under its512-token budget. Three initial fragment checks missed comma-separated numbers; the original checker output is retained, and a second explicitly labelled check ignores thousands separators. This is not a representative independent accuracy benchmark or a claim of16/16 expert-graded correctness.

Generative factual/PDF/image/audio results remained uncertain when no validated general confidence calibration was available; a matching fragment does not change that status. The initial complex programming trace motivated the classification/routing correction; the separate real retest uses a3072-token/90-second budget and does not replace the original result. Provider timeouts, quota limits and failed local Advanced role validation remain honest availability constraints. No new model weights, API key, paid service or fabricated health/accuracy metric was introduced.

Hardware samples never collect serial numbers. Inside the Codex sandbox, macOS blocked physical-memory/processor sysctl queries; arm64/platform/free-memory sampling still worked, and the conservative configured model-size cap remains active. Missing hardware fields are explicitly null with a partial-detection status. Earlier direct hardware evidence identifies this deployment as Apple M2/8GB; new sampling does not pretend blocked details were read.

The prior mixed adaptive/fixed benchmark did not establish an overall accuracy advantage (81.25% versus87.5%); this patch does not relabel those results or claim full submission compliance. Intent and complexity classifier targets from earlier work remain unmet. Existing trained artifacts, user database/history/authentication and API credentials are preserved.

## Reproduce

```bash
cd "/Users/nisha/Downloads/NeuroRoute"
.venv/bin/python -m scripts.validate_local_first
.venv/bin/python -m scripts.validate_local_suite
.venv/bin/python -m pytest -q
cd frontend
npm test -- --run
npm run lint
npm run build
```

The first command uses an isolated temporary database and a zero-model-call budget. Optional test dependencies are in backend/requirements-train.txt. The usual start.command continues to launch the existing application.

## Coding retest and verification-budget correction

The real retest classified the request as coding/Complex and selected llm:advanced+verify with gemini-3.6-flash. Generation completed in35.83seconds; the remaining verification path exhausted the90second request budget. The original stopped result is retained in results/local-first-coding-retest.json. No code correctness claim is made.

That trace exposed discarded response text after a verification-budget stop. Execution now preserves a completed generative response in the answer panel while retaining stopped status, unverified/incomplete verification, unavailable numerical confidence and meets_requirement=false. Extracted tool parameters are never exposed as a final answer by this fallback. A fault-injected regression verifies the behavior without spending additional cloud quota. No saved historical trace was rewritten as successful.

## Final deployed verification

Restarted the agent-owned application session after all source changes. The real backend returned2 days,3 words, invalid-date clarification and undefined-division disclosure with a zero-model-call budget. Gemini credentials remained configured. Registry and browser currently show9/9 operational Hybrid components; this is a time-bounded actual status, not a permanent availability guarantee. Browser Studio showed the true parse→compute→verify→compose graph and zero AI /one tool calls for both calendar and literal-text requests. Dark navy layout, existing controls and stored history remain intact. No manual restart is needed.
