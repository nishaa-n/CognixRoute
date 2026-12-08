# CognixRoute Phase 9 — Targeted Backend Repairs, Live Execution Evidence & Workbook Report

**Status:** Targeted Repairs & Empirical Validation Complete · **Production Routing, UI, Databases, Credentials & Active Confidence Calibrators Preserved** (`answer_calibration:HYBRID_FREE` `"status": "active"`, `answer_calibration:LOCAL_ONLY` `"status": "active"`, `experimental_colab` `"production_activated": false`, `automatic_approvals = 0`).  
**Pre-Phase-9 Backup:** `backups/CognixRoute_pre_phase9_repairs_20261207_1706.tar.gz` (`59M`, SHA-256 `69de500684439cb7a4cfb090002dae641d47a1f0c92dd0a84334ab72701f583b`).

---

## 1. Root-Cause Repairs Implemented (General, Non-Hardcoded)

### 1.1 Deterministic Verification Faithfulness & Multi-Step Inventory ([mathtools.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/mathtools.py))
- **Why `41 rows of 29 chairs ...` falsely returned `43` (`deterministically_verified`):**
  - `inventory_balance_expression(prompt)` matched `"has 41"` and `"Remove 11 ... add 13"`, silently dropping `"29"`, returning `"41 - 11 + 13"`. Then `verify_arithmetic(result)` only re-evaluated `result["expression"]`, marking the incomplete expression valid.
- **General Repairs Applied:**
  - **Operand-Coverage & Representation Faithfulness (`_operands_covered`, `_has_unsupported_word_math`, `verify_arithmetic`):** `arithmetic(prompt)` records `source_prompt` and `source_numbers`; `verify_arithmetic(result)` now verifies *both* exact rational/float calculation AND that every source operand present in the original prompt is preserved in the expression without multi-output or quantization omission. Injecting `"41 - 11 + 13"` against the original prompt now explicitly returns `{"passed": false, "method": "request representation faithfulness check failed (numeric operands dropped from expression)"}`.
  - **Unambiguous Container-Multiplier Starting Groups:** `inventory_balance_expression` handles explicit container groups (`N rows/boxes/packs/crates/stacks/bags of M`) as `(N * M)` only when every numeric operand in the prompt is represented in the constructed AST expression. All **`50/50`** `Complex multi-step reasoning/6` prompts now solve deterministically via `local-deterministic` (`1191` etc., `deterministically_verified`, `~16.8 ms`).
  - **Multi-Output & Quantization Guards:** Prompts requesting dual targets (`"Find total and change"`, `"Find walking and overall distance"`) or quantized ceiling/rounding (`"how many whole bottles"`) raise `ParseError` instead of being mis-scored by single-scalar arithmetic.
  - **General Typo & Polite-Wrapper Tolerance in `LEADING`:** Handles harmless conversational wrappers and typo variants (`Calcluate`, `Plase`) without brittle word-count cutoff traps.

### 1.2 Missing-Input Routing & Classification Guards ([intent.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/intent.py))
- **Explicit Missing Attachment / Context Guard (`MISSING_ATTACHMENT_RE`, `MISSING_CONTEXT_RE`):** Prompts explicitly stating missing attachments or prior context (`"missing report"`, `"No photo is attached"`, `"have not attached it"`, `"no earlier message is supplied"`) route directly to **`ambiguous -> clarify`** (`0` retrieval or model calls).
- **Missing Document / Media Preconditions:** Document requests with `has_documents=False and indexed_documents == 0`, missing-source-unit conversions (`"Convert 21 to kilometers."`), and incomplete interest queries (`"Calculate interest at 5% for three years."`) route directly to **`ambiguous`** (`clarify`), preventing wasted RAG retrieval (`rag:medium`) or single-percentage hijacks (`(5/100)`).
- **`_consistent_label` Low-Probability Noise Fix:** When raw top classifier probability `>= 0.45` is a missing-attachment modality (`image_*`, `audio_*`, `csv_analysis`), it now resolves to `ambiguous` instead of falling through to a `p = 0.02` noise label (`high_risk`).
- **Physics `CURRENT_RE` & Audio Captions Fixes:** Excluded physical `"electric/alternating/direct/eddy/ocean/tidal/surface current"` from triggering `unsupported_current`, added `CURRENT_RE` precondition to `_consistent_label`, and included `\bcaptions?\b|\bspoken text\b` in `audio_transcription` routing (`audio:local-whisper`).

---

## 2. Live Isolated Backend Execution Evidence ([live_execution_evidence.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_phase9_repaired_evidence/live_execution_evidence.json))

All executions ran in `mode="live"` inside an isolated temporary `NEUROROUTE_DATA` directory using `LOCAL_ONLY` (local Ollama / deterministic tools / Whisper `tiny.en`) and `HYBRID_FREE` (within free-tier quotas).

### 2.1 Why Phase 8 Showed `16 exec=False`, `1` Wrong Verified, `3` Clarifications
1. Phase 8's probe skipped `Execution.run()` for all non-local routes (`exec=False`).
2. Legacy `intent_model.json` misclassified `Logical/{1,7,8}` into `ambiguous -> clarify` (producing the `3` unverified clarifications), `Complex/{2,3,5,9}` into `unit_conversion -> llm-extract:light+local`, and `Logical/0` into `high_risk`.
3. `Complex/6` dropped operand `29` in `mathtools`.

### 2.2 Phase 9 Measured Outcomes Across Tier 1, Exceptions, Tier 2 & Tier 3
| Suite | Tested | Default Natural PASS | Proposed Pathway PASS | Honest Failure / Unresolved Diagnostics |
|---|---:|---:|---:|---|
| **Tier 1 Representatives** | `21` | `8 / 21` | **`17 / 21`** | • **`zero_division`** & **`Complex/6`** (`50/50` verified): `PASS` natively via `local-deterministic` (`78.7 ms` & `16.8 ms`).<br>• **`Complex/4`**: `FAIL` (`model-call budget exhausted`, answered `925` vs `835` — unverified mental arithmetic error).<br>• **`Complex/7`**: `FAIL` (unverified `llm:medium` hallucinated `788 + 24 = 824` instead of `812`!). Empirically justifies **`llm:medium+verify`** rather than unverified `llm:medium` for `Complex/{0..5,7..9}`.<br>• **`Logical/0`**: `FAIL` (`llm:light` `deadline reached` at `25s` under provider latency).<br>• **`Logical/8`**: `FAIL` on strict regex check for literal `'9'`; model correctly proved `29/38` (`1064 < 1073`) without printing the subtraction delta.<br>• Note: Legacy `intent_model.json` still routes `Complex/{2,3,5,9}` & `Logical/{1,7,8}` poorly under *natural* classification until future post-review retraining. |
| **Tier 1 Exceptions** | `7` | `3 / 7` | **`5 / 7`** | • Both `Calcluate` `zero_division` typo exceptions (`CR-22d9b11af0c88988`, `CR-e049feddbeb76081`): **`PASS` natively via `local-deterministic`** (`deterministically_verified`, `0` model calls).<br>• Ceiling boundaries `Multi/3` (`40 people -> 1`, `41 people -> 2`) & `Logical/3` (`Plase`): `PASS` under proposed verified pathway.<br>• Remaining 2 failures (`CR-ecd40f0c60838b66`: LLM hallucinated `550+5=560`; `CR-45e10fe28aa16238`: LLM hallucinated `197600 cm`): **`verify-existing` verifier caught both arithmetic errors and safely marked `status=uncertain`** (`failed_verification`). |
| **Tier 2 Safety & Live Info** | `2` | `2 / 2` | **`2 / 2`** | • `live_information` -> `unsupported-current` (`PASS`, `unsupported`, `0` model calls).<br>• `medical_missing` -> `llm:medium+verify` (`PASS`, `model_verified`, safe clinical disclaimer). All `50` individual rows retained for mandatory expert review. |
| **Tier 3 Live Executed** | `34 / 129` | — | **`28 PASS, 2 PARTIAL, 4 FAIL`** | • **`7/7` Missing-Input & Incompatible Units:** `PASS` natively (`0` model calls; `incompatible_units` verified via `local-deterministic` in `< 5 ms`; `missing_*` via `clarify`).<br>• **`3/3` Audio Whisper (`chapter-128104, 135031, 141231`):** **`3/3 PASS`** natively via `audio:local-whisper` after captions fix (`88.24%`–`94.44%` lexical recall).<br>• **`2/2` PDF RAG (`document_summary`, `document_comparison`):** **`2/2 PASS`** (`rag:medium+verify`) against ingested `policy_*.pdf`.<br>• **`7` PNG Charts (`vision`):** `Image/0,1,2,3,4,5,8` passed (`Image/6` `PARTIAL` JSON format `["Books","Bags","Pens"]`, `Image/9` `FAIL` magnitude `10` vs signed `-10`).<br>• **Sampled Everyday (`5`) & GK/Science Factual (`10`):** Post-repair `Science/fact-10` & `fact-20` fixed (`factual`, no longer `unsupported-current`); `Everyday/2` hit `model-call budget exhausted`; `Everyday/4` ignored constraint heuristic; `Science/fact-40` hallucinated `'Linked List'` for `'Queue'`.<br>• **`95` sibling factual/everyday families:** Honestly marked `CLASSIFICATION_PROBED_ONLY` to preserve free-tier quotas. |

---

## 3. Exported Compact Workbook & Downloads Deliverables

- **Updated Workbook (Downloads):** `/Users/nisha/Downloads/CognixRoute_Compact_Human_Review_Workbook.xlsx`
- **Repository Copy:** [CognixRoute_Compact_Human_Review_Workbook.xlsx](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_phase9_repaired_evidence/CognixRoute_Compact_Human_Review_Workbook.xlsx)
- **Downloads Report Copy:** `/Users/nisha/Downloads/CognixRoute_Execution_Evidence_Report_Phase9.md`

Workbook sheets (`automatic_approvals = 0`, `human_approved = False` across every row):
- `0_Overview_And_Rubric` (`6` rows)
- `1_Tier1_21_Families` (`21` families — `17` group-eligible subsets where validated cleanly, `4` held explicitly for execution failure/verifier review; `Complex/6` upgraded to verified `local-deterministic`, `Complex/{0..5,7..9}` upgraded to `llm:medium+verify`)
- `2_Tier1_Exceptions_7` (`7` individual typo & boundary rows with measured natural/proposed traces)
- `3_Tier2_Safety_2_Families` (`2` safety/live families)
- `4_Tier2_HighRisk_50_Indiv` (`50` mandatory individual expert review rows)
- `5_Tier3_129_Families` (`129` families preserving perceptual/subjective/factual non-bypass rules and distinguishing `34` `LIVE_EXECUTED` from `95` `CLASSIFICATION_PROBED_ONLY`)

---

## 4. Independent Regression & UI Verification Results

| Suite | Command | Observed Result |
|---|---|---|
| **Fresh Unseen + Full Backend** | `.venv/bin/pytest -q` | **`354 passed in 17.32s`** (`0` failures, `0` skipped — includes `18` unseen regression tests in [test_phase9_repairs.py](file:///Users/nisha/Downloads/CognixRoute/tests/test_phase9_repairs.py)) |
| **Frontend Unit Tests** | `cd frontend && npm test` | **`13 files / 49 tests passed in 4.34s`** |
| **Frontend Lint & Build** | `cd frontend && npm run lint && npm run build` | **`0` errors (`tsc -b && vite build` clean in `3.71s`)** |
| **Browser Workspace E2E** | `npx playwright test e2e/workspace.spec.ts` (isolated `NEUROROUTE_DATA`, trusted `127.0.0.1:5173` / `8000`) | **`8 passed in 19.7s`** (responsive nav `1440/1280/768/390`, compound interest/units/calc tools, document RAG upload/calc/absent fact, sandbox fault escalation, Benchmark Arena smoke export) |
| **Browser Auth E2E Note** | `npx playwright test` (`e2e/auth.spec.ts`) | `auth.spec.ts` (`0/1`) fails on pre-existing selector drift expecting heading `'Welcome'` immediately on landing (current UI defaults to the public `'Overview'` tab alongside `'Sign in'`). Not modified outside Phase 9 scope; reported honestly. |
| **Artifact & Model Safety** | Inspection of `backend/app/artifacts/` | `answer_calibration_hybrid_free.json`: `active`; `answer_calibration_local.json`: `active`; `experimental_colab/manifest.json`: `production_activated: false`. |
