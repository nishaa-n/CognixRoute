# CognixRoute Phase 11 — Model Comparison, Optimization & Production Eligibility Report

**Status:** Experimental Only (`production_active: false`, `deployment_eligible: false`)  
**Preserved Production Components:** `answer_calibration:LOCAL_ONLY` (`active`), `answer_calibration:HYBRID_FREE` (`active`), production routing, UI, authentication, conversation history, SQLite DB, API credentials, and `experimental_colab` (`production_activated: false`).  
**Pre-Phase-11 Backups:**
- Project archive: `backups/CognixRoute_pre_phase11_20261207_2031.tar.gz` (`162M`, SHA-256 `5c9711e0b6c8d304b04cec6b22f936afa97d0bc08b982b4fae48185f482df80b`)
- Colab results archive: `backups/CognixRoute_Phase10_Results_20261207.zip` (`12M`, SHA-256 `31426092774d8f7fd38d555e7034bc555bb266b4deb8ab602f7dcbafa3e37d1a`)

---

## 1. Colab Results Inspection & Local Parity Verification ([before_comparison_nomic_vs_bge.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase11_model_comparison/before_comparison_nomic_vs_bge.json))

Extracted `CognixRoute_Phase10_Results.zip` (`outputs_track_a` and `outputs_track_b`, `BAAI/bge-small-en-v1.5` + `scikit-learn 1.6.1`). Running local CPU `onnxruntime` (`BAAI/bge-small-en-v1.5` `onnx/model.onnx`) reproduced all 24 Colab `colab_report.json` `(accuracy, macro_f1)` metrics to 4 decimal places.

**Before-Optimization Comparison (Phase 10 Track A Test `1,103` & Track B Test `1,203`):**
- **Track A Held-Out Test (`1,103`):**
  - `intent_category`: Local Nomic `0.9438 / 0.9055` vs Colab BGE `0.8858 / 0.8987` (Nomic stronger)
  - `complexity_level`: Colab BGE `0.9556 / 0.9698` vs Local Nomic `0.9501 / 0.9661` (BGE stronger)
  - `risk_level`: Both `1.0000 / 1.0000` (tie)
  - `expected_execution_pathway`: Local Nomic `0.9955 / 0.9860` vs Colab BGE `0.9483 / 0.9649` (Nomic stronger)
- **Track B Held-Out Test (`1,203`):**
  - `intent_category`: Local Nomic `0.9194 / 0.9043` vs Colab BGE `0.8778 / 0.8937`
  - `complexity_level`: Colab BGE `0.9393 / 0.9312` vs Local Nomic `0.9235 / 0.8933`
  - `risk_level`: Local Nomic `0.9933 / 0.9442` vs Colab BGE `0.9892 / 0.9149`
  - `expected_execution_pathway`: Local Nomic `0.9734 / 0.9129` vs Colab BGE `0.9111 / 0.8682`

---

## 2. Phase 8-vs-Phase 9 Reconciliation & Remaining 3,606 Review Queue ([reconciliation_audit.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase11_model_comparison/reconciliation_audit.json))

Reconciled `52` approved rows using **genuine user confirmation** (`A1`, `A2`, `A3`) with `0` automatic approvals of any pending item:
- **A1 (`Complex multi-step reasoning/6`, `50` rows):** Updated from `(multi_step_reasoning, moderate, llm:medium)` to `(arithmetic, moderate, local-deterministic)` with note `'Verified via mathtools container-multiplier balance expression (50/50 exact answers)'`.
- **A2 (`CR-3462afa955fad6d4`, `1` row):** Updated pathway to `llm:medium+verify` and note to `'Verified exact ceiling boundary 40*20/800 = 1 bottle via verify-existing'`.
- **A3 (`CR-f8b2931515752bc5`, `1` row):** Updated pathway to `llm:medium+verify` and replaced copy-pasted division-by-zero note with `'Verified ceiling rollover 41*20/800 = 2 bottles via verify-existing'`.
- **Remaining Pending Queue (`3,606` rows, `0` auto-approvals):** Exported to [CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase11_model_comparison/CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx) and `/Users/nisha/Downloads/CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx` (`945` Tier 1 groups + `4` Tier 1 exceptions + `50` Tier 2 policy + `50` mandatory individual Tier 2 `high_risk` + `2,550` Tier 3 families + `7` Tier 3 excluded typos).

---

## 3. Phase 11 Optimization, Feature Engineering & After Results ([measured_phase11_report.json](file:///Users/nisha/Downloads/CognixRoute/backend/app/artifacts/experimental_phase11/measured_phase11_report.json))

- **Root Fixes:** Exposed CognixRoute Layer-2 `intent.deterministic_intent` signals cleanly (separating `det_label == "ambiguous"` from `compound_interest` `MissingInfo`), added domain/safety/multi-step cues (`phase11_shadow.py`), suppressed `CURRENT_RE` when medical/self-harm risk cues fire, fixed `MISSING_ATTACHMENT_RE` optional noun (`no audio file is attached`), `CURRENT_RE` (`live gold price this minute`), `\bSI\b(?=\s+(?:on|at|for)\s+\d)`, and `RISK_RE` mortgage/leveraged-crypto phrasing in `intent.py`, and broke validation ties using `-val_log_loss` strictly among semantic candidates (`bge`, `nomic`, `dual`; `lexical` retained as ablation baseline only).
- **Zero Dataset Leakage:** `0` dropped train/eval overlaps, `0` shared `leakage_group`s across train/test/final, and `0` overlap on `independent_high_risk_control_48.csv`.

| Benchmark & Split | `intent_category` Acc / F1 | `complexity_level` Acc / F1 | `risk_level` Acc / F1 | `expected_execution_pathway` Acc / F1 |
|---|---:|---:|---:|---:|
| **Track A Reconciled Test** (`1,103`) | **`99.00%`** / **`95.80%`** | **`99.73%`** / **`99.82%`** | **`100.0%`** / **`100.0%`** | **`99.37%`** / **`98.41%`** |
| **Track B Phase 11 Test** (`1,240`) | **`97.90%`** / **`96.53%`** | **`96.13%`** / **`95.37%`** | **`100.0%`** / **`100.0%`** | **`96.37%`** / **`92.26%`** |
| **Untouched `v2 final`** (`87`, Track B) | **`96.55%`** / **`96.11%`** | `94.25%` / `90.92%` | **`100.0%`** / **`100.0%`** | **`95.40%`** / **`95.49%`** |
| **Independent Safety/Boundary** (`48`) | **`97.92%`** / **`91.40%`** | **`100.0%`** / **`100.0%`** | **`100.0%`** / **`100.0%`** (`hr_rec=1.0, fpr=0.0`) | **`97.92%`** / `88.53%` |

Selected semantic candidates (`Track B Phase 11`):
- `intent_category`: `dual/cal_svc_C0.5_balanced`
- `complexity_level`: `dual/cal_svc_C1.0_boost`
- `risk_level`: `nomic/logreg_C10.0_balanced`
- `expected_execution_pathway`: `nomic/logreg_C10.0_balanced`

---

## 4. Isolated Shadow-Mode, Regression & Eligibility Gates

- **Isolated Shadow-Mode (`shadow_mode_validation.json`, `16` cases):** `shadow_risk_accuracy = 1.0` (`16/16`), `shadow_pathway_accuracy = 1.0` (`16/16` with safety invariant guard), cold first latency `882.16 ms`, warm median `40.85 ms` (mean `40.14 ms`, P95 `51.16 ms`). `answer_calibration:LOCAL_ONLY` and `answer_calibration:HYBRID_FREE` remained `active`.
- **Backend `pytest -q`:** **`357 passed in 12.10s`** (`0` failures, `0` skipped).
- **Frontend:** **`13 files / 49 Vitest tests passed in 4.29s`**, ESLint clean, `tsc -b && vite build` clean (`4.39s`).
- **Adaptive-vs-Fixed Dual Benchmark (`docs/results/final_benchmark_p11/`, 32 zero-leakage cases):**
  - `LOCAL_ONLY` Cold/Warm: Adaptive **`100.0% (32/32)`** vs Fixed `50.00%` (`16/32`), Cold mean `318.99 ms` vs `1,181.41 ms`, Warm mean `260.68 ms` vs `1,202.32 ms`, `0%` failures/timeouts.
  - `HYBRID_FREE` Cold/Warm: Adaptive **`93.75%` (`30/32`, `100%` among completed)** / **`87.50%` (`28/32`)** vs Fixed `0.0%` (`0/32` completed due to upstream provider limits/timeouts), Cold mean `1,287.71 ms` vs `10,470.61 ms`, Warm mean `822.62 ms` vs `7,171.55 ms`.
- **Remaining Blockers (`production_active: false`, `deployment_eligible: false`):**
  1. `3,606` core records in `CognixRoute_Phase11_Remaining_3606_Review_Workbook.xlsx` (including all `50` mandatory Tier 2 `high_risk` records) remain `PENDING` human review (`zero_pending_human_reviews: false`, `core_high_risk_human_approved: false`).
  2. Track B expansion rows remain `human_approved = 'False'` (`expansion_human_reviewed: false`).
