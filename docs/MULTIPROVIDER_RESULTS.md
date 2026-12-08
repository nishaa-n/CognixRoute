# CognixRoute multi-provider integration — 6 December 2026

Extended the existing graph planner, execution engine, nine logical components, registry and benchmark runner. No router replacement, credential replacement, authentication redesign or database migration.

## Modified files

`backend/app/cloud_providers.py` (new): official catalog discovery; Groq/OpenRouter text/image chat adapters; optional native SSE chunk callback; normalized usage, latency and cost; pooled connections; per-account/model scheduling; response quota headers; bounded deadlines; account/model cooldowns; free-model validation.

`backend/app/providers.py`, `routing.py`, `execution.py`: existing graph selection and fallback integration, provider provenance, free-plan enforcement, shared model counters, request-scoped response memoization/concurrent deduplication, real observation cost estimates. Cached duplicates report zero additional attempts/tokens/cost and carry a cache-hit flag. Caches never cross inference requests, accounts or benchmark arms. Existing Gemini retry/backoff and Ollama admission controls remain.

`backend/app/main.py`, `component_health.py`, `configuration.py`: catalog/status APIs, cached discovery/recovery, credential-safe configuration loading and shutdown. Existing API endpoints are retained. `/api/providers/catalog` adds configured external models with actual health; `/api/providers/status` includes provider summaries.

`backend/app/benchmarks.py`: paired-run local percentage, quota-related escalation count, availability failover completion rate and explicitly labelled conservative cloud-call-avoidance counterfactual. Historical runs without telemetry return unavailable rather than invented values.

`frontend/src/main.tsx`, `RouteIntelligence.tsx`: actual provider names, health, reported remaining requests, fallback history and benchmark metrics, using existing cards. Registry cards remain fixed at 370px with internal scrolling.

`.env.example`, `tests/conftest.py`, `tests/test_cloud_providers.py`: documented settings and isolated regression/failure-injection coverage. Existing `.env` credentials are unchanged; only non-secret policy and model mapping settings were added.

## Configuration and safety

Existing Gemini/Groq free accounts with billing disabled were explicitly confirmed by the user. `FREE_TIER_ONLY=true` is enabled in this installation. Free-plan confirmation is operator evidence, not an API-verified billing statement. Confirmation is bound to each credential's SHA-256 prefix; changing a key requires reconfirmation. Gemini additionally requires membership in `GEMINI_FREE_MODELS`. Its existing working configured model IDs were retained in that allowlist. Never add paid-only models to this allowlist.

New installations: copy `.env.example` to `.env`, restore existing credentials privately, configure only catalog-supported role IDs, set `GEMINI_FREE_PLAN_CONFIRMED`/`GROQ_FREE_PLAN_CONFIRMED` only for billing-disabled free accounts, and set their `*_FREE_PLAN_FINGERPRINT` to the first 12 hex characters of SHA-256 of the corresponding key. The existing installation is configured already. Do not print or share the keys. OpenRouter does not require a plan attestation: every strict-mode request must use a current `:free` catalog entry with zero values for all advertised price fields; paid provider fallback is disabled and prompt/completion max-price constraints are zero.

Catalogs are cached for one hour. Missing credentials, stale/missing catalogs and unknown free eligibility fail closed. Catalog presence is not a functional health pass. Actual usage headers are retained with timestamps; unknown remaining balances stay unknown. Groq request/token headers are model scoped; OpenRouter 429 blocks its account as well as the model. Gemini existing account/project blocking remains independent. Recovery timestamps without a documented reset are next eligibility checks, not guaranteed quota reset times. New providers use one attempt per graph selection, then bounded graph failover; no nested retry storm. Gemini retains bounded exponential retry/backoff.

API provider prices are estimates, not actual billing. Groq catalog list prices remain visible even on an operator-confirmed free account; no billing expenditure is fabricated. OpenRouter verified free pricing is zero. Unknown usage/pricing remains unavailable.

## Models validated

Official authenticated catalogs returned HTTP 200: Groq 11 models, OpenRouter 424. OpenRouter `/api/v1/key` reported `is_free_tier=true`; no private key metadata is included in release files.

Real factual generation passed:

- `groq:openai/gpt-oss-20b`: Tokyo; 481.26ms; 194 reported tokens.
- `groq:openai/gpt-oss-120b`: Tokyo; 434.37ms; 191 reported tokens.
- `openrouter:liquid/lfm-3-1.7b:free`: Tokyo; 1310.21ms; 146 reported tokens.

Real role checks passed: Groq 20B light and verifier, Groq 120B advanced and verifier, OpenRouter LFM light. Advanced test independently checks packet count/remainder; verifier test checks one true and one false arithmetic claim. Additional configured OpenRouter role candidates were catalog validated, not all functionally tested. Existing Gemini/Ollama functional checks remain separate. Runtime Model Registry showed 9/9 logical components operational via actual cached role/tool checks, with primary and fallback displayed separately.

Capabilities are the intersection of catalog declarations and implemented paths. New adapters support text and declared image chat; audio stays on the existing Gemini/local transcription path. Media support is not inferred merely from model size. New-provider image execution has not been exercised live. Native SSE is covered by transport tests; the existing UI continues its graph-event streaming rather than introducing a new token-streaming UI.

## Tests

279 backend regression tests passed, including 18 new provider tests. Frontend: 24 tests passed, lint passed, production build passed. Existing build-size advisory remains. Four standalone Playwright responsive tests could not launch Chrome under macOS sandbox restrictions (SIGABRT/EPERM); no UI assertion ran in that attempt. The running application was instead inspected through the attached browser: real Groq/primary/fallback statuses displayed and all nine cards measured 370px, with overflowing contents scrolling internally.

Controlled transport tests separately inject Gemini 429/daily exhaustion, Groq timeout, 503 outage, auth failure, key rotation and exhausted cloud quotas. They assert graph failover, local eligibility, recovery, provider isolation, free-only paid-model blocking, deadlines, bounded attempts, native stream usage, capability filtering, counters and concurrent deduplication. These are simulated failures, not live provider-outage evidence. Existing regression tests cover deterministic tools, escalation, confidence, budgets, documents, uploads and benchmarks.

## Actual paired benchmark

Same six cases and fixed-medium baseline, identical evaluation rubric. Ground truth/reference routing labels are not supplied to inference. Both captures retain all results.

| Metric | Initial adaptive | Final adaptive | Final fixed |
|---|---:|---:|---:|
| Correct / attempted | 6/6 | 6/6 | 6/6 |
| Accuracy | 100% | 100% | 100% |
| Mean latency | 2846.50ms | 561.26ms | 544.48ms |
| Median latency | 15.55ms | 4.28ms | 509.29ms |
| P95 latency | 11762.86ms | 1969.91ms | 706.65ms |
| Timeout outcomes | 1/6 | 0/6 | 0/6 |
| Request failures | 0/6 | 0/6 | 0/6 |
| Model calls | 4 | 4 | 6 |
| Tokens | 1366 | 1978 | 2275 |
| Estimated list-price USD | unavailable/partial | 0.00080189 | 0.00116210 |
| Fully local requests | 4/6 | 4/6 | 0/6 |

The initial timeout was local verifier cold-load/execution. Adding a separately tested Groq 120B verifier candidate retained independence from the 20B synthesis model and reduced an actual factual request from 15 seconds to 1324ms. No answer was deleted or declared calibrated to hide the timeout. Final adaptive mean is still 3.08% slower than fixed; P95 is also worse. Advantages on this small sample: 33.33% fewer model calls, 13.05% fewer tokens, 31% lower estimated list-price cost and much lower median latency. These are not provider billing savings. There were no live availability failures in the final run, so observed live failover recovery rate is unavailable, not 100%. Six cases are insufficient for a broad accuracy or superiority claim. Earlier 30-case results remain in `docs/results/phases3-6` and are not relabelled as a new multi-provider evaluation.

Evidence: `docs/results/multiprovider/` includes both paired benchmark captures, live probes, role checks and actual runtime traces. Benchmarks remain in the existing application history. Execution observations use namespaced provider/model IDs and trace references, including latency, verification, tokens, estimated costs and failure/escalation details. Existing trained policy/artifacts are retained; no new training gain or calibrated confidence claim is made from these small smoke runs.

## Startup

```sh
cd "/Users/nisha/Downloads/NeuroRoute"
bash start.command
```

Open http://127.0.0.1:5173. Backend: http://127.0.0.1:8000/api/health. Keep the terminal open; Ctrl+C stops owned services. Directory/internal identifiers remain NeuroRoute for compatibility; displayed branding and ZIP root are CognixRoute.

Official references: https://console.groq.com/docs/models ; https://console.groq.com/docs/rate-limits ; https://console.groq.com/docs/billing-faqs ; https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties ; https://openrouter.ai/docs/api/reference/limits ; https://ai.google.dev/gemini-api/docs/pricing . Catalog and live test evidence take precedence over guessed model names.
