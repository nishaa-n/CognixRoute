# Repair plan (executed)

Constraints: no rebuild from scratch, preserve design, no fabricated results, live/sandbox separation, secrets server-side.

| Priority | Item | Status |
|---|---|---|
| P0 | Arithmetic, scientific, percentages, finance (CI/SI/EMI/discount/% change/P&L), statistics, algebra as typed deterministic handlers with independent verifiers (`mathtools.py`, `numparse.py`) | Done |
| P0 | Dedicated unit engine with exact factors, affine temperature, SI vs IEC storage, currency refusal (`units.py`) | Done |
| P0 | Hybrid intent classification (rules + trained model + context constraints) (`intent.py`) | Done |
| P0 | Local-tool-only graphs; specific no-route reasons (`routing.py`) | Done |
| P0 | Per-model quota, 429 decomposition, backoff, cooldown, circuit breaker, failover (`providers.py`) | Done; verified with mock transport, not with the real key |
| P0 | Stale response fix (request IDs, abort, guards) (`main.tsx`) | Done + tested |
| P1 | Capability-first planner, profiles, budgets, cost, confidence, escalation (`routing.py`, `execution.py`) | Done |
| P1 | Fair benchmark, robust grading, matched comparison (`benchmarks.py`) | Done; live comparison pending user's key |
| P2 | Intent classifier dataset/training/evaluation (`scripts/build_intent_dataset.py`, `scripts/train_intent.py`) | Done |
| P2 | Route-policy collect/fit/evaluate/activate, calibration (`learning.py`) | Done; live fit blocked on data |
| P2 | Hybrid RAG, section-aware chunks, dedup, deletion (`storage.py`, `evidence.py`) | Done |
| P2 | Vision (incl. chart → calculator) and audio pathways | Implemented; not executed live here (no key) |
| P3 | UI repairs, docs, samples, e2e tests | Done |

Backup: `storage.init()` copies the SQLite database to `data/backups/neuroroute-pre-v3-<timestamp>.db` (SQLite online backup API) before migrating an existing database. Legacy observations are kept and excluded from learning; legacy traces are labelled "LEGACY v0.2" and excluded from dashboard metrics by default.
