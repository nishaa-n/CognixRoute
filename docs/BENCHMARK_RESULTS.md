# Benchmark results (measured in this build environment, 2026-12-04)

**No live Gemini comparison was run.** The archive contained no `.env`; the new API key exists only on the user's machine. The results below are therefore (a) live-mode runs with **no model available**, which measure only the local-tool pathways, and (b) sandbox runs, whose LLM outputs are fixtures. Neither establishes real model quality, cost or latency gains. Raw files: `docs/results/benchmark-*.json`.

## A. Live mode, no API key (real tools; models unavailable)

| heldout_v3 (59 run, 2 audio skipped) | Adaptive | Fixed (fixed_medium) |
|---|---|---|
| Correct / attempted | **39 / 59 (66.1 %)** | 0 / 59 |
| Completed | 39 | 0 (baseline model not configured) |
| Accuracy among completed | 100 % | — |
| Model calls | 0 | 0 |
| Tool calls | 43 | 0 |
| Median latency, correct cases | 5.17 ms | — |

All 39 arithmetic, financial, conversion, document-retrieval, document-calculation and CSV cases were answered correctly with zero model calls. The 20 failures are the factual, reasoning, explanation and image cases, which need a model and correctly returned *no feasible route* with specific reasons. Matched latency: not comparable (no case correct in both arms). Smoke (8): adaptive 7/8, fixed 0/8.

## B. Sandbox (fixtures; pipeline validation only)

| heldout_v3 | Adaptive | Fixed |
|---|---|---|
| Correct / attempted | 41 / 59 | 9 / 59 |
| Model calls | 41 | 59 |
| Escalations | 8 | 0 |
| Matched successful cases | 9 | 9 |
| Matched mean latency | 21.8 ms | 13.6 ms (**adaptive 60 % slower**) |

The adaptive advantage here comes from local tools answering deterministic cases that a fixture "model" cannot. The fixed arm is faster on matched cases because the fixture has no real latency and the adaptive path adds classification, planning and verification overhead. This negative latency result is kept.

## What remains to measure (requires the user's key)
```
python -m scripts.benchmark --mode live --dataset smoke_v3 --baseline fixed_medium --allow-live
python -m scripts.benchmark --mode live --dataset heldout_v3 --baseline fixed_medium --allow-live   # ~60 fixed + ≤~70 adaptive calls
```
Expected on the free tier: `gemini-3.6-flash` (advanced and verifier) has a very low daily quota; the adaptive engine will cool it down after the first daily-quota 429 and fail over, and the result will record those escalations.
