# Manual test guide

Start: `bash start.command` → open http://127.0.0.1:5173. Top-right selector = **Live mode** unless a step says Sandbox. Sample files: `datasets/samples/`.

## 0. Configuration check (Model Registry)
1. Model Registry → info bar shows "API key configured (fingerprint …)". **Pass:** fingerprint shown, key never shown. If not configured: edit `.env`, click **Reload .env**.
2. Shared-model note lists `gemini-3.6-flash → advanced + verifier`. **Pass:** present when both use it.
3. Each tool card: **Test connection** → "Test passed". Each model card: one test (consumes 1 request; repeat within 60 s returns cached). **Pass:** latency shown; on failure the category (e.g. `quota_daily`, `auth`) is shown and the card turns amber with a cooldown time.
4. **Disable** Calculator → Studio "Calculate 12*13" → *No feasible route … calculator unavailable (disabled by user)*. Re-enable.

## 1. Inference Studio — deterministic (works with no key)
| Input | Expected answer | Expected route / nodes | Pass criteria |
|---|---|---|---|
| Calculate 12*13. | 156 | local-deterministic: parse → compute → verify → compose | model calls 0 (0), DETERMINISTICALLY VERIFIED, 99 % |
| Calculate 240/8+15. | 45 | same | |
| Calculate (25+15)*4. | 160 | same | |
| Calculate seven squared plus three cubed. | 76 | same | |
| What is 15% of 2,500? | 375 | same | |
| Calculate the square root of 144. | 12 | same | |
| Divide 50 by zero. | "Undefined: Division by zero is undefined" | same | status completed |
| Compound interest example button | ₹23,466.40 (final ₹73,466.40) | same | steps show P, r, t, n |
| …compounded monthly / quarterly; "fifty thousand rupees at eight percent for two years" | correct CI | same | |
| Compound interest on ₹50,000 for 5 years | asks for the annual interest rate | | status needs_clarification, no escalation |
| Convert 5 km to m / 2.5 kg to grams / 25°C to Fahrenheit / 72 km/h to m/s / 3 hours to minutes | 5,000 m / 2,500 g / 77 °F / 20 m/s / 180 min | conversion nodes | never mentions principal |
| Convert 10 USD to INR | "Not supported … exchange-rate source" | | no invented rate |
| Multi-tool example | two numbered answers | two parallel branches | tool calls 2 |
| Mean and standard deviation of 2, 4, 4, 4, 5, 5, 7, 9 | mean 5; sample 2.13809; population 2 | | |
| Solve 2x + 3 = 11 | x = 4 | | |

## 2. Documents (Knowledge Base, works with no key)
1. Knowledge Base → upload `sample_company_policy.txt` (and/or `.pdf`). **Pass:** row shows chunks, pages, sha. Re-uploading the same file does not duplicate.
2. Test retrieval: "probation period" → passage with "90 days", citation `[sample_company_policy.txt, p. 1, Leave and Working Arrangements]`, chunk id, relevance, duration.
3. Studio, select the document under Knowledge sources (or leave none: explicit policy questions search all):
| Question | Expected |
|---|---|
| According to the company policy, how many days of annual paid leave? | 24 days + citation |
| …remote work days per month? | 12 days |
| …annual professional certification reimbursement? | ₹18,500 |
| …annual employee training allowance? | ₹25,000 |
| …probation period? | 90 days |
| …project codename? | SilverOrbit-729 |
| …is multi-factor authentication mandatory? | mandatory |
| …policy ID? | NR-2026-47 |
| …what is the CEO's name? | "The provided documents do not contain this information." |
| Document + calculator example (37 employees) | ₹6,84,500.00 (= 684,500) with cited sentence; route rag-local-calc |
4. Delete the document → retrieval for it returns an error/no evidence.

## 3. Model-backed (needs the key; consumes quota)
| Input | Expected route (auto) | Pass |
|---|---|---|
| What is the capital of Japan? | llm:light (gemini-3.1-flash-lite), 1 call | Tokyo; HEURISTIC label; tokens and estimated cost shown |
| What is the chemical formula for water? / How many sides does a hexagon have? | llm:light | H2O / six |
| TCP vs UDP explanation | llm:medium (auto) | covers reliability, ordering, connection, applications |
| Complex reasoning example, Accuracy profile | llm:advanced+verify with verifier on a different model | MODEL VERIFIED or escalation log |
| Same with Economy | cheaper route | different route + rationale |
| Attach `sample_chart.png`: "Which product is highest, which lowest, total, and difference?" | vision:<tier> → chart_compute | Product D, Product C, 600, 120 (vision values not independently verified) |
| Attach `sample_meeting_audio.wav` (create with `bash scripts/make_sample_audio.sh` on macOS): "What day, time and room?" | audio:<tier> | Monday, 10:30 AM, Delta 204 |
| Attach `sample_sales.csv`: "total, average, highest month, lowest, rows" | local-csv (no model) | 90,000; 18,000; May; 12,000; 5 |

## 4. Budgets and recovery
- Max model calls 0 + "What is the capital of Japan?" → no_feasible_route "needs 1 model calls > budget 0". "Calculate 12*13" still works.
- Max API cost 0.000001 + factual question → rejected (estimated cost exceeds cap); blank cap → runs.
- Sandbox → fault "Invalid tool arguments" + "Calculate 12*13" → escalation log: invalid_tool_parameters → llm-extract route → 156.
- Sandbox → "HTTP 429 on first model" + factual question → provider_rate_limit_minute → re-plan to another model.
- Sandbox → Accuracy + "Failed verification" + TCP/UDP → failed_verification → regenerate on different model.
- Cancel during a live model run → status cancelled.

## 5. Other pages
- Execution Traces: search, complexity and status filters, click to reopen in Studio, Export JSON. Legacy v0.2 traces labelled.
- Overview: metrics derive from `/api/metrics` (legacy excluded); latency chart shows completed runs only.
- Benchmark Arena: Estimate resources → Run benchmark (smoke first) → per-case table, click a row for answer/grading, JSON/CSV export, Cancel.
- Adaptive Learning: classifier card TRAINED · LOADED with held-out metrics; policy state; Collect → Fit → Evaluate → Activate; activation refused if validation fails; Reset requires confirmation.
- Settings: change threshold/model calls, Save, refresh page and restart backend → persisted. Invalid values rejected (HTTP 422).

## Troubleshooting
| Symptom | Meaning / action |
|---|---|
| No feasible route … GEMINI_*_MODEL not configured | Set model IDs in `.env`, Reload .env |
| `quota_daily` / cooling down until … | Free-tier daily quota spent for that model ID; other tiers are used automatically; resets after Pacific midnight |
| `auth` | Key invalid/revoked; replace in `.env`, Reload |
| `model_not_found` | Model ID wrong for this key; Model Registry → `/api/providers/models` lists available IDs |
| Cost "Partial"/"Unavailable" | A used model lacks a price in `pricing.json`/`MODEL_PRICING_JSON` |
