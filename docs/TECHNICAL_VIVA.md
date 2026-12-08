# Technical viva preparation

**Why not always use the best model?** Most requests don't need it. Arithmetic, conversions, CSV statistics and document lookups are solved exactly by local tools in milliseconds with zero API cost; simple facts are fine on a light model. The advanced model is reserved for complex or high-risk work.

**How is the graph chosen?** Candidates are built from capability blocks, rejected by hard constraints (availability, modality, verification requirement, call budget, deadline, monetary cap), then scored: utility = w_q·quality − w_c·cost − w_l·log-latency − w_r·(1 − reliability). Quality is a prior blended with validated learned success rates.

**How is escalation different from retrying?** Each failure is classified (provider quota, invalid parameters, insufficient evidence, failed verification, invalid structured output, …) and mapped to a change in the pathway: exclude the failed model, switch to LLM extraction, expand retrieval, raise the tier, or regenerate on a different model. Identical retries of the same failed operation are not counted as escalation.

**Is confidence a probability?** No, unless calibration passes. It is labelled by evidence kind: deterministic recomputation, evidence grounding, cross-model verification, or a heuristic prior. Platt calibration activates only with ≥50 graded live samples and a held-out Brier improvement.

**What did you train?** An intent classifier (TF-IDF + logistic regression, 1,643 synthetic examples, family-disjoint splits, 0.78 held-out accuracy model-only). A route-performance policy (smoothed table + logistic) fitted in sandbox; the live policy is not fitted yet because it needs graded executions with real models. We did not train Gemini.

**How do you handle 429?** Per model ID: Gemini's QuotaFailure/RetryInfo details distinguish per-minute from per-day exhaustion. Per-minute: short bounded retry if the Retry-After is small, else cooldown. Per-day: cooldown until Pacific midnight, never retried. The planner sees the model as unavailable and fails over; every attempt counts against the call budget.

**Independence of verification?** Advanced and verifier share gemini-3.6-flash, so the verifier picks a different available model; if none exists, same-model verification is flagged.

**Is the benchmark fair?** Same cases, files, evidence access and budgets; alternating order; no cache; the baseline never escalates; latency compared only on matched correct cases; negative results kept (sandbox matched latency was 60 % slower for adaptive).

**Security?** Key only in the server `.env`, fingerprinted not logged; traces redacted; whitelisted AST evaluator (no eval); upload signature/size checks; retrieved text treated as untrusted; optional access token; rate limit; bounded loops.
