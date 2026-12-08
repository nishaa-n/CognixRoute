> Superseded availability: the subsequent dynamic discovery repair achieved verified **9/9**. See [QUOTA_AVAILABILITY_REPAIR.md](QUOTA_AVAILABILITY_REPAIR.md). The 8/9 findings below are retained as historical evidence.

# Component restoration — 6 December 2026

The installed project was repaired directly. No key was generated, purchased or exposed. The active `.env` contained an empty Gemini credential, while two earlier copies of the same project contained matching existing credentials. Only the empty active credential was restored. Other credentials were preserved. The backend successfully reloaded the project-relative configuration, and the user restarted it after code changes.

## Actual component execution

| Component | Result | Evidence |
|---|---|---|
| Light LLM | Operational | Factual JSON answer: Tokyo; provider token usage and measured latency recorded |
| Medium LLM | Operational | Correct evaporation/condensation distinctions; measured provider usage |
| Advanced LLM | Unavailable | Primary gemini-3.6-flash and full-model fallback gemini-3.5-flash return daily free-tier quota exhaustion |
| Verifier LLM | Operational through fallback | gemini-3.1-flash-lite accepted the correct arithmetic claim and rejected the incorrect claim; primary remains quota-exhausted |
| Calculator | Operational | Arithmetic and compound-interest input/output checks; routed probability result 2.8%, zero model calls |
| Unit Conversion | Operational | 5 km = 5,000 m; zero model calls |
| Document Retriever | Operational | Ingested temporary retention document, retrieved correct 30-day fact, removed temporary document |
| CSV Analysis | Operational | Actual CSV sum 10+20 = 30 |
| Metadata Extraction | Operational | Actual CSV metadata reports one data row |

**Verified operational availability: 8/9. The 9/9 target is unmet.** A successful connection response is no longer sufficient evidence of role functionality. Lighter advanced alternatives produced incorrect packet/remainder results on a fixed reference calculation and were rejected; those failures are retained. gemini-2.5-flash appeared in model discovery but generation returned model-not-found for this key, so it was not retained. Discovery therefore establishes listed model IDs, not generation entitlement. No lighter model is silently presented as a fully functional Advanced component.

## Repair behavior

- Logical component routing considers configured fallback models; disabled components remain disabled.
- Role checks use fixed, independently checked reference outputs and record actual latency, token usage, attempts and estimated API cost where pricing is available.
- Component health distinguishes a healthy fallback from an unavailable primary. Overview and Model Registry use the same backend registry and show the actual 8/9 count after restart.
- Background monitoring runs every 60 seconds. Successful role checks are cached for six hours to limit quota use; failures are retried only when provider cooldown and local limits permit. Daily quotas are not bypassed. Primary models are reconsidered after cooldown even while a fallback operates.
- Existing bounded retries, exponential backoff, circuit breaking, Pacific quota reset scheduling and request budgets remain in effect. Authentication/model-not-found failures receive bounded re-probes after one hour instead of remaining permanently blocked.
- Local tool checks execute independently of Gemini and persist actual measured durations. UI refreshes do not trigger additional provider probes.
- Primary quota recovery cannot be verified live until the provider permits execution. Automated tests cover quota fallback, disabled components, failed functional outputs, cache expiry, configuration recovery and genuine cached measurements. They do not pretend to be observed provider recovery.

## Validation

195 backend tests passed. 24 frontend tests passed. Frontend lint and production build passed (existing bundle-size advisory remains).

After the user restarted the backend, its registry exposed the new primary/fallback fields and correctly reported eight operational components. Browser verification confirmed matching Overview and Model Registry counts, explicit verifier fallback, advanced quota exhaustion, and updated functional role test timestamps.

Live inference after restart: Tokyo, 2.8% probability of at least two failures, and 5,000 m conversion all completed. Mathematical requests used zero model calls. See the raw execution records for exact timings and resource usage.

## Remaining submission limitations

Provider restrictions prevent certifying 9/9 now. Both selected advanced models are in daily-quota cooldown; recovery will be probed automatically after cooldown. Additional API keys, billing and credits were not enabled. No promise is made that a provider reset will restore entitlement.

This component repair does not establish general benchmark accuracy above 95%, accepted-answer accuracy of 95–100%, or classifier metrics above 95%. The prior independent classifier evaluation (accuracy 87.36%, weighted F1 about 0.868) and its failures remain intact; no test examples were moved into training and no new training result is claimed. Existing trained artifacts, observations, history, UI layout and execution logic are preserved. Small passing functional tests are not a substitute for broad independent evaluation.

Raw records: `docs/results/components/`. Initial failures and unsuitable fallback results remain alongside successful executions. No credentials are included.
