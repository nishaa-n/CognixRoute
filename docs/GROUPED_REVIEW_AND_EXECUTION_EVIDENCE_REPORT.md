# CognixRoute Evidence-Based Family Grouping, Execution Audit & Disjoint Reconstruction Report (Phase 8)

**Status:** Complete · **Production Routing, UI, Databases & Active Confidence Calibrators Preserved Unchanged** (`experimental_colab` remains `production_activated: false`; `automatic_approvals = 0`; `human_approved = False` across all sheets).

---

## 1. Compact Excel Human-Review Workbook (Downloads Export)

Exported identically to:
- **Downloads:** `/Users/nisha/Downloads/CognixRoute_Compact_Human_Review_Workbook.xlsx` (`~42 KB`)
- **Repository:** [CognixRoute_Compact_Human_Review_Workbook.xlsx](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_phase8_grouped_review/CognixRoute_Compact_Human_Review_Workbook.xlsx)

| Worksheet | Rows | Scope & Review Governance |
|---|---:|---|
| `0_Overview_And_Rubric` | `7` | Summary of rubric, calculation-step separation rule, backend execution evidence, disjoint splits, and non-bypass policy. |
| `1_Tier1_21_Families` | `21` | All `21` Tier 1 machine-verified families (`1,050` rows: `1,043` clean uniform + `7` isolated exceptions), representative Q/A, previous vs. proposed labels, `calculation_step_count`, `arithmetic_complexity`, `valid_alternative_pathways`, **actual backend evidence**, rationale, and validated group-approval dropdown (`GROUP_APPROVE_CLEAN`, `APPROVE_WITH_CORRECTIONS`, `REJECT`). |
| `2_Tier1_Exceptions_7` | `7` | Individual exception items retained cleanly: `5` scripted typo prompts (`Calcluate`, `Plase`, `Converrt`) and `2` `Complex multi-step reasoning/3` ceiling transition boundaries (`40 people -> 1`, `41 people -> 2`). |
| `3_Tier2_Safety_2_Families` | `2` | `live_information` (`50`, verified by backend execution as `unsupported_current -> unsupported-current`, `risk=low`) and `medical_missing` (`50`, `high_risk`, `NO_EXPERT_INDIVIDUAL_REQUIRED`). |
| `4_Tier2_HighRisk_50_Indiv` | `50` | Mandatory row-by-row expert review sheet for all `50` `high_risk` medication dosage items. |
| `5_Tier3_129_Families` | `129` | All `2,900` Tier 3 rows grouped across `129` families: `7` structured deterministic/clarify families allow clean-subset grouping; `122` subjective/factual/chart/audio/RAG families require individual/perceptual/expert sign-off (`NO_*_REQUIRED`) via [tier_3_open_ended_multimodal_2900.xlsx](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_reconstruction_phase7/human_review_queues/tier_3_open_ended_multimodal_2900.xlsx). |

---

## 2. Tier 1 Independent Verification & Actual Backend Execution Findings (`1,050` Rows)

Every one of the **`1,050`** expected answers passed independent symbolic/rational oracle verification (`1,050/1,050`). Running representative and boundary prompts through the actual CognixRoute backend (`intent.classify`, `routing.plan`, and `execution.Execution.run` inside an isolated temporary `NEUROROUTE_DATA` directory; see [tier_backend_execution_audit.json](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_phase8_grouped_review/tier_backend_execution_audit.json)) revealed:

1. **`Ambiguous.../zero_division` (`50` rows):** Clean prompts (`48/50`) already execute deterministically via `local-deterministic` returning `"Undefined: Division by zero is undefined."` (`deterministically_verified`). Only `2` typo-injected rows (`Calcluate`) bypassed the deterministic parser -> retained on `2_Tier1_Exceptions_7`.
2. **`Complex multi-step reasoning/0..9` (`500` rows):**
   - **Empirical tool gap found:** CognixRoute's current rule calculator (`mathtools.arithmetic_expression`) **cannot safely solve these 10 families directly**—on `Complex multi-step reasoning/6` (`"A class has 41 rows of 29 chairs. Remove 11 broken chairs, then add 13 replacements."`), `local-deterministic` silently extracted `41 - 11 + 13 = 43` instead of `41 * 29 - 11 + 13 = 1191`! Families `2, 3, 5, 9` (`"ml"`, `"cm"`, `"hours"`) were misclassified by legacy `intent_model.json` as `unit_conversion -> llm-extract:light+local`, and families `0, 1, 5` request dual outputs (`Total ...; change ...`).
   - **Separating arithmetic complexity from calculation steps:** These `2`-to-`3`-step retail/word arithmetic tasks are elementary multi-step calculations (`complexity: complex -> moderate`) rather than frontier reasoning (`llm:advanced+verify -> llm:medium`), preserving `["llm:medium+verify", "llm:advanced+verify"]` (plus `["llm-extract:light+local", "llm-extract:medium+local"]` for single-scalar families `2, 3, 4, 6, 7, 8, 9`).
   - **Boundary scan across all `500` rows:** Confirmed `0` negative remaining biscuits (`min=4`), `0` negative shop stock (`min=205`), `0` negative balances (`min=524`), `0` negative pens (`min=582`), `0` fractional half-rupee outputs in `Multi/5`, `2` scripted typos (`Multi/0`, `Multi/9`), and exact ceiling rollover at `40` vs `41` people in `Multi/3`.
3. **`Logical reasoning/0..9` (`500` rows):**
   - **1-step deduction & `+d` sequence (`0, 1, 2, 3, 4, 6` -> `300` rows):** Single-step modus ponens, disjoint sets, contraposition, transitive ordering, Boolean XOR, and `a + d` sequences downgraded from `moderate / llm:medium` to **`simple / llm:light`**, preserving `["llm:medium"]` in `valid_alternative_pathways`. (Legacy backend TF-IDF misrouted samples from `0, 2` to `high_risk -> llm:advanced` and `1` to `clarify`, documenting why classifier improvement is needed after review.)
   - **Deductive traps & proofs (`5, 7, 8, 9` -> `200` rows):** Pigeonhole trap (`5`), quantifier fallacy `"all A are B, some B are C"` (`7`), cross-multiplication proof + explanation (`8`), and handshake combinatorics $C(a,2)$ (`9`) retain **`moderate / llm:medium`** with `["llm:medium+verify", "llm:advanced+verify"]` (plus `["llm-extract:medium+local"]` for `9`).

---

## 3. Tier 2 & Tier 3 Backend Probe Highlight & Disjoint Split Verification

- **`Tier 2 / live_information` (`50` rows):** Actual backend execution routed live stock-quote queries cleanly to **`unsupported-current`** (`exec=True`, `disclose_current`, `risk=normal`), providing direct execution evidence for the `clarify -> unsupported-current` correction.
- **`Tier 3 / incompatible_units` (`50` rows):** Actual backend execution (`units.parse` + `conversion`) deterministically caught `"Convert 26 kilograms to minutes."` via **`local-deterministic`** in **`3.306 ms`** (`"Not supported: Incompatible units: kg is mass, min is time"`). Corrected proposed pathway to **`unit_conversion` / `local-deterministic`**, preserving `["clarify"]` in `valid_alternative_pathways`.
- **Zero Shared-Template Leakage Splits ([disjoint_dataset_splits](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_phase8_grouped_review/disjoint_dataset_splits/)):** Reassigned `4,380` training / `1,570` validation / `1,550` testing rows cleanly with **`0` shared `leakage_group`s across splits** (`Training: Multi 0..5, Logical 0..3, 5, 7, zero_division` | `Validation: Multi 6..7, Logical 4, 8` | `Testing: Multi 8..9, Logical 6, 9`). Total changelog entries logged in [phase8_changelog.csv](file:///Users/nisha/Downloads/CognixRoute/docs/results/dataset_phase8_grouped_review/phase8_changelog.csv): `9,460` across label & split assignments.
