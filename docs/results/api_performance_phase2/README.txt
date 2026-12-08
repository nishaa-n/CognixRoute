CognixRoute API performance training — 7 December 2026

Implemented in the existing application; UI, authentication, credentials, history and production model weights preserved. Production promotion remains blocked.

MEASURED EXECUTION
Previous 16-case result: 75% accuracy, 18.75% failures, 6.25% timeouts.
Final same-case regression: 100% accuracy, zero failures/timeouts; mean 71.31 ms versus fixed local 828.97 ms. This is a development regression, not unseen evaluation.
Fresh 30-case supported-task-heavy test: adaptive 96.67%, fixed local 43.33%; means 462.74 vs 795.49 ms, medians 7.18 vs 639.06 ms. Adaptive failure/timeout rates 3.33% each; fixed zero. Adaptive used 5 model attempts versus fixed 30, 570 vs 5417 tokens. Complete adaptive cost unavailable because failed attempt usage is incomplete. Local external cost is zero; this does not measure electricity/hardware expense.
The fresh test is deliberately deterministic-heavy, with document source values, CSVs, literal code-output tasks, factual questions and one reasoning case. It does not establish 95% general-user accuracy or high-risk answer safety. No failed attempts were removed.

FIXES
- Preserve comma-separated values inside explicit statistical lists.
- Deterministic GST handler and rational verification, currency-prefixed profit parsing and percent-aware output.
- Explicit final claims before intermediate financial figures.
- Exact cited sentence recovery when model citations fail, with named-subject grounding safeguards intact.
- Tiny-corpus TF-IDF retrieval avoids loading a separate embedding model; larger-corpus existing semantic embeddings/caches preserved.
- Bounded static interpretation of print(len(LITERAL)) and print(bool(LITERAL)); no submitted code is executed.
- Acronym questions use concise factual routing, avoiding unnecessary classification calls.
- Unvalidated candidate route suggestions cannot escalate a simple request beyond the existing feasible planner choice.
- Shared security boundaries and role-specific prompts across all provider adapters; low reasoning effort for Groq GPT-OSS.
- Numeric grading recognizes displayed LaTeX result values and units. Original grading and two explicit reference errata are retained.

REAL API OBSERVATIONS
Gemini: 18 attempts, 18/18 correct with audited numeric grading; original grader recorded 17/18. One conversion equation was incorrectly scored using its conversion factor instead of its final result. Zero transport failures/timeouts.
Groq: 18 attempts, 15/18 correct, one failed response, zero timeouts. Some answers were truncated under the original 192-token development cap. Notebook default is now a bounded 384 tokens; this is configurable and recorded per request.
OpenRouter: one rate-limited attempt in the confirmed collection; an earlier empty-response attempt is retained separately. No retry loop or paid fallback was used.
Gemini estimated provider list price was USD 0.003106; this is NOT actual billed expenditure. Free accounts were operator-confirmed with billing disabled; APIs do not certify billing tier. Missing usage/cost stays unavailable.

TRAINING AND REVIEW
Latency and selection-correctness estimators trained from 37 actual measured rows, split 13/12/12 with disjoint task families. Exported candidates remain inactive. Latency validation MAE improved over its constant prior; see full report for actual metrics. Offline matched-provider selection comparison uses saved real responses, not newly simulated outcomes. Accuracy and latency trade-offs are both retained.
Separate answer-confidence calibration is blocked: minimum 50 train, 15 validation, 15 test and both correctness classes are required. No artificial errors or inflated confidence were introduced. Token model is blocked by missing failed-response usage.
1,050 pending answers independently recomputed/proven, zero mismatches. 3,000 answers still need review. All 4,050 full label records retain human route/safety review. Original dataset CSVs and splits unchanged.
Nine independent high-risk classification/verification checks passed. Actual high-risk answer safety requires human review; the original risk candidate still lacks high-risk training coverage.

COLAB FILES (Downloads)
CognixRoute_API_Performance_Training.ipynb
CognixRoute_API_Training_Package.zip
Upload the notebook to Colab and run cells in order. Upload the package when prompted. Enter keys through Colab Secrets/getpass; no keys are bundled. Confirm free accounts for supplied credentials. Drive checkpoints preserve observations/counters. Default cap 12 attempts/provider, no hidden retries, stop-on-failure/cooldown, 7-second spacing, 25-second requests and 10-minute run bound. Caps do not reveal remaining account quota.
Exports JSON candidates, original/audited observations and genuine reports. No production import/activation is performed. More actual independently split outcomes are needed for calibration; do not approve labels or fabricate failures to satisfy gates.

VALIDATION
324 backend tests and 48 frontend tests passed; frontend lint/build passed. Authenticated live status after restart showed Provisional, 30-case 96.67% result, 4050 pending labels and production_active=false.
Notebook syntax, package hashes/credentials and extracted-package offline refit are checked locally. The external Colab runtime has not been executed by Codex.

Official references:
https://ai.google.dev/gemini-api/docs/rate-limits
https://console.groq.com/docs/rate-limits
https://console.groq.com/docs/reasoning
https://openrouter.ai/docs/api/reference/limits
