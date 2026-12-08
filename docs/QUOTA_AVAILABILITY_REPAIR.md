# Model availability and quota repair — 6 December 2026

Implemented directly in the existing CognixRoute project. The user restarted the installed backend and all validation below used that running backend. UI, credentials, nine logical components, classifiers, execution history and local tools were preserved.

## Verified result: 9/9 operational components

| Component | Operational underlying model/tool | Actual validation |
|---|---|---|
| Light LLM | gemini-3.1-flash-lite | Factual role check and end-to-end Tokyo answer |
| Medium LLM | gemini-3.5-flash-lite | Correct evaporation/condensation role check |
| Advanced LLM | gemini-3.8-flash (discovered fallback) | Correct multi-step packet calculation: 39 packets, zero remainder; complex inference completed |
| Verifier LLM | gemini-3.1-flash-lite (fallback) | Accepted correct claim, rejected incorrect claim; verified Advanced output with a different underlying model |
| Calculator | Local deterministic | Functional arithmetic/compound-interest checks; routed server probability = 2.8% |
| Unit Conversion | Local deterministic | 5 km = 5,000 m |
| Document Retriever | Local hybrid retrieval | Ingest/retrieve known retention target/delete temporary document |
| CSV Analysis | Local deterministic | Actual CSV values 10 and 20 summed to 30 |
| Metadata Extraction | Local deterministic | Actual CSV reports one data row |

The nine-component count is derived from successful role-specific functional checks and current provider state, not hardcoded. Successful checks are reused within their cache window. The previous failed role checks and primary quota failures remain in the earlier component report and raw records.

## Discovery and fallback

The existing key listed 67 model IDs. Discovery handles paginated responses and does not assume that listed models have generation entitlement or remaining quota. It filters candidates to general-purpose text Flash/Pro models with adequate context, excluding image, audio, agent, embedding and ambiguous alias IDs. Advanced discovery excludes lite models. A candidate must pass its actual role check before entering the persisted fallback pool.

The restarted monitor probed one candidate, gemini-3.8-flash, which passed on its first request. The actual response and usage were 39 packets / zero remainder, 365 total tokens, 5,874.08 ms, and estimated list-price API cost USD 0.0020595. No other model generation discovery probe was needed. A subsequent explicit recovery request reported that all enabled roles were operational and performed no probes.

Configured primary gemini-3.6-flash and configured fallback gemini-3.5-flash still report daily free-tier exhaustion. They remain unavailable; operational fallback status does not erase their failure. Advanced uses gemini-3.8-flash, while Verifier uses gemini-3.1-flash-lite. Available alternatives are preserved across restarts in SQLite, tied to the credential fingerprint; no environment credential was changed.

## Quota protection and recovery

- Quota and request state is keyed by actual model ID. Requests are persisted before each provider attempt, including failed attempts, and shared roles expose the same count.
- Calls to the same underlying model use a serialized scheduling lane, preventing queued roles from racing RPM checks or continuing after a preceding request exhausted the model.
- Daily quota, temporary request/token limits, project exhaustion, authentication/permission errors, invalid identifiers, network failures and functional output failures remain separate categories.
- Retry-After seconds and HTTP-date values are supported; long cooldowns are not shortened to two minutes. Existing bounded backoff, deadlines and execution budgets remain in effect.
- Key-level authentication failures and project-wide exhaustion suppress redundant probes of other models under the same key. Model permission failures remain model-specific. A changed credential fingerprint invalidates incompatible cached assignments and checks.
- Health probes use no retries, are capped at eight per rolling hour and 32 per rolling day, and successful role checks are cached for six hours. Incorrect functional outputs are quarantined for an hour instead of being re-probed every minute. Transient failed checks have a five-minute cache; longer provider cooldowns take precedence.
- Automatic discovery runs only for an unavailable enabled role, at most once an hour, with at most four candidates per sweep and the shared health-probe budget. It stops once the role passes. All-healthy UI polling and recovery requests make no generation calls.
- Primaries become eligible for a new functional check after their cooldown, even if a fallback remains operational. Recovery times are next eligible checks, not a promise about provider quota restoration. Daily-reset recovery uses the existing Pacific reset estimate; actual restored entitlement cannot be established before a successful subsequent provider call.
- The registry now exposes primary health, effective fallback, categorized reason, recovery timestamp, and explicitly unknown remaining provider quota. UI shows unavailable reasons and the next eligible recovery time without pretending that local counters reveal Google's full remaining balance.
- Mathematics, unit conversion and supported statistics continue to select local deterministic tools. No benchmark runs were used as health checks or generated to claim an accuracy improvement. Normal benchmark execution retains its existing user-selected constraints and budget enforcement.

## Live end-to-end execution

- Analyze how a distributed payment service should handle a database outage during a deployment. Compare rollback, failover and degraded operation, explain consis — **completed**; 3 provider attempts, 0 tool calls, 35996.729 ms; verification `model_verified`.
- What is the capital of Japan? — **completed**; 1 provider attempts, 0 tool calls, 1011.835 ms; verification `heuristic`.
- Three independent servers each have a 10% failure probability. What is the probability that at least two fail? — **completed**; 0 provider attempts, 1 tool calls, 14.981 ms; verification `deterministically_verified`.
- Convert 5 km to m — **completed**; 0 provider attempts, 1 tool calls, 4.906 ms; verification `deterministically_verified`.
- Calculate the mean of 2, 4, 6, 8. — **completed**; 0 provider attempts, 1 tool calls, 5.096 ms; verification `deterministically_verified`.

The complex request selected `llm:advanced+verify`, with synthesis on gemini-3.8-flash and verification on gemini-3.1-flash-lite. It completed with three provider attempts (including the existing bounded response-completeness handling), zero escalations, and model verification. This is a live functionality check, not proof of factual accuracy or a calibrated 95% correctness score. The existing heuristic confidence remained explicitly uncalibrated.

Shared-count validation: Light and Verifier both increased from five to seven observed requests on gemini-3.1-flash-lite (one factual call plus one verifier call), rather than double-counting per logical component. Advanced's gemini-3.8-flash increased from one to three. Medium remained at two. Probability, conversion and mean calculations each used zero provider attempts and one local tool call; their results were 2.8%, 5,000 m and 5 respectively.

Browser verification confirmed that Overview and Model Registry both displayed 9/9, Advanced and Verifier disclosed different fallback IDs, and exhausted primary state remained visible.

## Automated validation and limits

201 backend tests passed; 24 frontend tests passed; frontend lint and production build passed. An existing bundle-size advisory remains. Tests cover genuine-output gating, discovery candidate filtering, cache/quarantine, probe budgets, shared persisted counters, credential-wide failure suppression, cooldowns and role fallback.

Remaining provider balances are unavailable through the application's model-discovery API. Availability means successful execution was observed and current cooldown state permits use; it cannot guarantee future quota or uptime. Live quota-reset recovery of the still-exhausted primaries has not yet been observed. No API credits, paid services, new keys or fabricated benchmark, pricing, accuracy or confidence results were introduced.

Raw discovery, component tests, execution traces and final registry snapshots are retained under `docs/results/quota-repair/`.
