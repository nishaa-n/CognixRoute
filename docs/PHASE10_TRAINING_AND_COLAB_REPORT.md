# CognixRoute Phase 10 — Reviewed Label Import, Experimental Semantic Training & Free-Tier Colab Package

**Status:** Experimental Only (`production_active: false`, `deployment_eligible: false`)  
**Preserved Production Components:** `answer_calibration:HYBRID_FREE` (`active`), `answer_calibration:LOCAL_ONLY` (`active`), production routing, UI, authentication, SQLite DB, API credentials, and `experimental_colab` (`production_activated: false`).  
**Pre-Phase-10 Backups:**
- Project archive: `backups/CognixRoute_pre_phase10_20261207_1857.tar.gz` (`59M`, SHA-256 `77ef1faaa00f5dbd6e060dd16c05b33bf6120773e1954a908b1782b34cbeacda`)
- Reviewed workbook snapshot: `backups/CognixRoute_Compact_Human_Review_Workbook_reviewed_20261207_1857.xlsx` (`48K`, SHA-256 `40ea7006c37da1b9a5f75f100ba8e06b21d11ff4f371addf6f9662684e7f40ef`)

---

## 1. Human-Review Workbook Inspection & Exact Import Counts ([import_human_reviews_phase10.py](file:///Users/nisha/Downloads/CognixRoute/scripts/import_human_reviews_phase10.py))

Verified `/Users/nisha/Downloads/CognixRoute_Compact_Human_Review_Workbook.xlsx` (`phase8_grouped_workbook` schema across 6 sheets, SHA-256 `40ea7006c37da1b9a5f75f100ba8e06b21d11ff4f371addf6f9662684e7f40ef`):

- **Exact Resolution of the `4,050` Originally Pending Records:**
  - **Human-Approved:** **`444`** (`101` Tier 1 + `0` Tier 2 + `343` Tier 3)
    - Tier 1 Sheet 1 Clean Subsets (`98`): `Ambiguous.../zero_division` (**`48`**, `2` typo rows excluded per reviewer note) + `Complex multi-step reasoning/6` (**`50`**, approved under Phase 8 workbook labels `multi_step_reasoning / moderate / llm:medium`).
    - Tier 1 Sheet 2 Individual Exceptions (`3`): `CR-22d9b11af0c88988` (`zero_division` typo `'Calcluate 5 divided by zero'`), `CR-3462afa955fad6d4` (`Complex/3` `40 people` ceiling), `CR-f8b2931515752bc5` (`Complex/3` `41 people` ceiling — provenance anomaly noted: reviewer pasted `'Division by zero correctly handled'` on this bottle row).
    - Tier 3 Sheet 5 Clean Subsets (`343`): `incompatible_units` (`49`, `1` typo excluded), `missing_audio` (`50`), `missing_conversion` (`47`, `3` typos excluded), `missing_document` (`50`), `missing_image` (`50`), `missing_principal` (`48`, `2` typos excluded), `unclear_reference` (`49`, `1` typo excluded).
  - **Quarantined Pending:** **`3,606`** (`949` Tier 1 + `100` Tier 2 incl. all `50` `high_risk` rows + `2,557` Tier 3 incl. all `11` excluded clean-subset typo exceptions + `2,550` unapproved subjective/multimodal rows). **`0` automatic approvals** added.
  - **Rejected:** **`0`**.
- **Full `7,500` Core Totals:** `3,450` deterministically validated + `444` human-approved = **`3,894` eligible core records** ([eligible_core_dataset.csv](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase10_training/eligible_core_dataset.csv)); `3,606` quarantined ([quarantined_pending_dataset.csv](file:///Users/nisha/Downloads/CognixRoute/docs/results/phase10_training/quarantined_pending_dataset.csv)).

---

## 2. Dataset Expansion, Feature Engineering & Measured Results ([measured_phase10_report.json](file:///Users/nisha/Downloads/CognixRoute/backend/app/artifacts/experimental_phase10/measured_phase10_report.json))

Built two leak-free datasets (`0` shared `leakage_group`s across `training`, `validation`, `testing`, `final`, and `0` dropped train/eval overlaps) with `768`-dim Ollama `nomic-embed-text:latest` embeddings + Word (`1-2`) / Char-wb (`3-5`) TF-IDF + `26` scaled structural/attachment/domain features (`has_attachment`, `attachment_type`, `RISK_RE`, `CURRENT_RE`, `MISSING_*_RE`, `META_RE`, `DOC_REF_RE`, `CALC_CUE_RE`, `deterministic_intent` parser flags, reasoning/concurrency cues, and numeric density):

1. **Track A — `track_a_eligible_only` (`6,840` rows):** Strictly `3,894` approved/validated core + `2,946` validated `intent_dataset_v2` (`4,639 train / 1,011 val / 1,103 test / 87 final`; `0` quarantined/unreviewed rows).
2. **Track B — `track_b_expanded` (`7,194` rows):** Track A + `+354` diverse zero-leakage multi-template examples covering `metadata` across splits, 4-domain `high_risk`, physics vs. live `"current"`, audio captions vs. QA, missing context, and moderate multi-step word problems (`4,801 train / 1,103 val / 1,203 test / 87 final`; expansion rows explicitly tagged `human_approved = 'False'`).

| Track & Split | `intent_category` Acc / Macro-F1 | `complexity_level` Acc / Macro-F1 | `risk_level` Acc / Macro-F1 | `expected_execution_pathway` Acc / Macro-F1 |
|---|---:|---:|---:|---:|
| **Track A Held-Out Test** (`1,103`) | `94.38%` / `90.55%` | **`95.01%`** / **`96.61%`** | **`100.0%`** / **`100.0%`** | **`99.55%`** / **`98.60%`** |
| **Track A Untouched `v2 final`** (`87`) | **`96.55%`** / **`96.78%`** | **`97.70%`** / **`96.30%`** | **`100.0%`** / **`100.0%`** | **`97.70%`** / **`97.26%`** |
| **Track B Held-Out Test** (`1,203`) | `91.94%` / `90.43%` | `92.35%` / `89.33%` | **`99.33%`** / **`94.42%`** | **`97.34%`** / **`91.29%`** |
| **Track B Untouched `v2 final`** (`87`) | **`97.70%`** / **`97.76%`** | **`96.55%`** / **`95.42%`** | **`100.0%`** / **`100.0%`** | **`97.70%`** / **`97.37%`** |

---

## 3. Free-Tier Google Colab Package & Remaining Blockers

- **Downloads Export:** `/Users/nisha/Downloads/CognixRoute_Phase10_Colab_Package.zip` (`292 KB`) containing `CognixRoute_Phase10_Training_Colab.ipynb` (free T4 GPU / CPU using open-source `BAAI/bge-small-en-v1.5`), `train_phase10_colab.py`, `imported_reviews_audit.json`, and both `track_a_eligible_only` & `track_b_expanded` CSV splits.
- **Remaining Blockers Preventing Production Promotion (`production_active: false`):**
  1. **`3,606` pending labels** in `CognixRoute_Training_7500` (including all `50` `Tier 2` `high_risk` items and `2,557` `Tier 3` subjective/multimodal items) still require human review; **`0`** core `high_risk` items are approved yet.
  2. **`intent_category` on Track A test (`94.38%`)** sits `0.62` pts below the `95.0%` target (`ambiguous -> unit_conversion: 19` from missing-unit clarifications + `scientific -> financial_other/arithmetic: 23`); **Track B test** (`91.94%` intent, `92.35%` / `89.33%` complexity) exposes remaining generalization gaps on completely unseen multi-template `ambiguous` (`36`) and financial-risk (`8`) prompts, plus its `+354` expansion rows require human sign-off.
  3. **`.venv/bin/pytest -q`:** **`354 passed in 11.81s`** (`0` failures, `0` skipped) after all edits.
