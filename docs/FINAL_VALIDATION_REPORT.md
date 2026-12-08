# Final validation report (2026-12-04, build environment: Linux, Python 3.13, Node 22, Chrome)

## Executed and passed
| Check | Result | Artifact |
|---|---|---|
| Backend tests (pytest) | **128 passed**, 0 failed | `docs/results/tests/backend-pytest.xml` |
| Frontend unit tests (vitest) | **8 / 8** | `docs/results/tests/frontend-vitest.json` |
| TypeScript (`tsc -b`) | pass | — |
| ESLint | pass | — |
| Production build (`vite build`) | pass | — |
| Browser e2e (Playwright, real backend + Vite, Chrome) | **8 / 8** (responsive 1440/1280/768/390, live local tools, document upload + grounded calculation + absent fact, sandbox labelled fault escalation, sandbox benchmark + JSON export) | `docs/results/tests/browser-playwright.json`, `docs/screenshots/` |
| Intent classifier training | held-out acc 0.7821 / macro-F1 0.7226 (model); hybrid 0.8405 → 0.9455 (post-fix, optimistic); unseen 19/20 | `docs/results/intent_*.json` |
| Benchmarks (live, no key; sandbox) | see BENCHMARK_RESULTS.md | `docs/results/benchmark-*.json` |
| Route-policy workflow | sandbox fitted + evaluated + activated (sandbox only); live fit refused (9 obs) | `docs/results/router-training/` |
| Secrets | no key material in backend log or traces (redaction test passes) | — |
| Persistence | settings survive app restart (test); DB migration with backup | `test_settings_persist` |

Regression coverage required by the brief: arithmetic (12*13, 240/8+15, (25+15)*4, seven squared plus three cubed, 15 % of 2,500, √144, divide by zero), compound interest (reference case ₹73,466.40/₹23,466.40, monthly, quarterly, words, decimal rate, missing rate, missing duration, different phrasings), conversions (all five), CSV, metadata, retrieval of all policy facts, absent CEO, 37-employee calculation (₹6,84,500), offline operation with no models configured, 429 daily quota (mock transport, labelled), provider 503 retries vs budget, verifier/advanced unavailable and failed verification (sandbox, labelled), invalid tool args, budget exhaustion, cancelled run state, unsupported file type, unseen paraphrases.

Defects found and fixed during validation: chunk citations carried the wrong section; scale suffix `k` swallowed kelvin ("0 K"); "₹2.5 lakh" mis-parsed (word replacement before scale handling); top-tier verification failure had no recovery; filler words defeated arithmetic parsing; two wrong hand-computed test constants (engine was correct); missing optional audio sample aborted benchmarks; question words treated as required evidence; fixed baseline escalated; learning artifacts ignored `NEUROROUTE_DATA`; graph chains unreadable when long.

## Not executed (blocked here; requires the user's machine/key)
- Loading the new Gemini key, model discovery, real connection tests (the user reports these passed via Codex; not re-run to avoid consuming quota, and impossible here without the key).
- Live LLM answers (factual, explanation, complex reasoning), vision, audio, live verification, live 429 behaviour, live benchmark comparison, live policy fitting, live calibration.
- Docker deployment; macOS-specific `setup.command`/`start.command` (logic unchanged except Python version check and `.env` override).

**Acceptance criteria not yet met:** "measured improvement over a fixed pipeline" with real models; "supervised routing policy fitted and loaded" in live mode; "image and audio processing work"; calibrated confidence. Each needs the commands in START_HERE.md §4–5 on the user's machine.
