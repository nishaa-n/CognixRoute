# Architecture (v0.3, engine 3.0)

```
Input ─► Analysis (intent.py) ─► Candidate graphs (routing.build_candidates)
          rules → trained model     hard constraints (availability, modality, verification,
          → context constraints     model/tool budget, deadline, monetary cap) ─► utility
          complexity, risk,         under profile + validated policy ─► best feasible DAG
          capabilities                         │
                                               ▼
                                     Executor (execution.py): parallel ready nodes,
                                     per-attempt budget reservation, deadline, cancel
                                               │
                                     compose ─► confidence (task-specific) ─┐
                                               ▲                            │ meets requirement?
                         classified failure ── recovery policy ◄────────────┘ no
                         (changes the pathway: exclude model / LLM extraction /
                          expand retrieval / raise tier / regenerate) ─► re-plan  (≤ max escalations)
```

## Modules (backend/app)

| Module | Responsibility |
|---|---|
| `numparse.py` | Currency, Indian/international grouping, scale words (lakh, crore, k), spelled-out numbers, Unicode operators, Indian-style formatting for INR |
| `mathtools.py` | Whitelisted-AST evaluator (no eval/exec); handlers: arithmetic, scientific, percentage, compound/simple interest, EMI, discount, % change, profit/loss, statistics (sample vs population), linear/quadratic algebra. Each has an independent verifier (exact `Fraction` recomputation, period-by-period compounding, amortisation to zero, root substitution) |
| `units.py` | Exact `Fraction` factors for length, mass, time, area, volume, speed, data (SI vs IEC), energy, pressure, power; affine temperature; dimensional check; round-trip verification; refuses currency (no rate source) |
| `tools.py` | CSV parsing/statistics/grouped totals/filters/argmax labels; metadata (PDF pages, CSV shape, PNG/JPEG dimensions, WAV duration); functional self-test |
| `intent.py` | Hybrid classifier: attachment modality → document reference → multi-tool split → deterministic parsers → trained TF-IDF+LR (pure-Python inference over `artifacts/intent_model.json`) → context constraints; complexity from structure/capabilities/modality/evidence/reasoning cues/ambiguity/risk |
| `routing.py` | Candidate graph building blocks; feasibility checks with reasons; utility; fixed baselines; verifier independence selection |
| `execution.py` | Node handlers, budgets (attempts incl. retries), cost, confidence, recovery, observations, traces |
| `providers.py` | Gemini REST client, per-model-ID quota/cooldown/circuit state (persisted), 429 decomposition, retries, pricing, discovery, connection tests, sandbox fixtures and labelled faults |
| `storage.py` | SQLite, migrations + backup, redaction, observations_v2, section-aware chunking, hybrid BM25 + hashed-vector retrieval, dedup |
| `evidence.py` | Extractive answers with absence detection, document quantity extraction, grounding check (citation labels + numbers), chart arithmetic |
| `benchmarks.py` | Datasets, grading, metrics, paired runner, CSV export |
| `learning.py` | Route collection, smoothed table + logistic predictor, validation, held-out counterfactual evaluation, gated activation, Platt calibration |
| `main.py` | FastAPI endpoints, SSE, auth token, rate limit, uploads |

## Example graphs (generated, not hard-coded)

| Request | Route | Nodes |
|---|---|---|
| Calculate 12*13 | `local-deterministic` | parse → compute(calculator) → verify_numeric → compose |
| Convert 5 km to m and calculate 12*13 | `local-deterministic` (multi_tool) | two parallel parse→convert/compute→verify branches → compose |
| Policy reimbursement × 37 | `rag-local-calc` | retrieve → extract_evidence → compute_evidence → verify_numeric → verify_evidence → compose |
| CEO's name (absent) | `rag-local-extractive` | retrieve → evidence_answer → verify_evidence → compose |
| Capital of Japan | `llm:light` | synthesize(light) → compose |
| Complex analysis (accuracy profile) | `llm:advanced+verify` | synthesize(advanced) → verify_model(different model) → compose |
| Chart total | `vision:<tier>` | vision_extract(JSON) → chart_compute → verify_numeric → compose |
| Deterministic parse failed | `llm-extract:light+local` | llm_extract(JSON) → compute → verify_numeric → compose |

## Profiles
Weights (quality, cost, latency, reliability-risk): auto (.55,.15,.15,.15), economy (.35,.45,.10,.10), speed (.35,.10,.45,.10), accuracy (.80,.03,.03,.14), custom = normalised user weights. Hard constraints apply first. All profiles legitimately pick the local calculator for exact arithmetic.

## Termination rule
- deterministic / evidence / high-risk: verification status must be accepted **and** score ≥ threshold (default 0.85), else classified failure → recovery.
- complex: verified when a verifier ran; accepted unverified (labelled heuristic) only when no verifier was used.
- simple low-risk (proportionate): accepted when a non-empty, non-truncated answer exists; labelled heuristic; threshold not applied and not faked.
- Fixed baselines: single pass, never escalate.
