# Benchmark methodology

**Arms.** *Adaptive*: the full CognixRoute engine (classification, planning, tools, models, verification, escalation, overhead included in latency). *Fixed*: one predetermined model chosen by `--baseline` (`fixed_light`, `fixed_medium` default, `fixed_advanced`, `fixed_advanced_verified`), given the **same evidence access** (retrieval chunks for document cases, deterministic CSV statistics for CSV cases, image/audio attached), no local math tools, no escalation, single pass. If the baseline model is unavailable the arm records the failure; it is never silently switched.

**Controls.** Identical prompts, files and budgets; alternating arm order per case; concurrency 1; no response cache; provider retries ≤2 per attempt; threshold 0.85; dataset version and baseline model recorded in the result `config`.

**Datasets.** `smoke_v3` (8), `heldout_v3` (61: factual 8, arithmetic 8, financial 7, conversion 7, reasoning 7, explanation 2, document retrieval 8, document calculation 4, CSV 5, image 3, audio 2). Cases whose sample file is missing are skipped and listed (`skipped_cases`), not counted.

**Grading** (`benchmarks.grade`). Numeric: currency/commas/Indian grouping normalised, numbers parsed, tolerance (abs and relative), the number must appear on the first line (or anywhere if the first line has no number), optional unit check. Text: accepted forms with word boundaries, rejected contradictions. Absent: an explicit absence statement. Open-ended: keyword-group rubric, labelled as a proxy, not a human judgement. Only `completed`/`uncertain` runs can be correct.

**Metrics.** Attempted, completed, correct, incorrect, failed, unsupported/clarification, task success rate (correct/attempted), accuracy among completed, failure rate, mean/median/P95 latency over all attempts, successful latency (correct only), tokens, estimated list-price cost (or unavailable), model attempts, tool calls, escalations, verified count. Latency improvement is computed only on **matched cases correct in both arms**; with none, it is "not comparable". Improvement = (baseline − adaptive)/baseline × 100; zero/None denominators yield None. Fewer than 30 cases triggers a sample-size warning.

**Resource check.** `POST /api/benchmarks/estimate` (or the CLI preamble) reports cases, likely local-only cases, adaptive upper-bound calls and fixed calls before running. The CLI refuses live runs without `--allow-live`.
