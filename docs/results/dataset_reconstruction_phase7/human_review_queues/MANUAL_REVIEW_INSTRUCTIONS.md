# CognixRoute Manual Review Instructions (4,050 Pending Labels)

## Important Safeguards
- **Automatic Approvals:** `0` (`human_approved = False` across all `4,050` items).
- Passing a deterministic calculation or reference check (`independently_verified`) NEVER automatically approves route selection, complexity classification, risk classification, factual currency, or multimodal legibility.
- Do **not** modify `unique_id`, `original_split`, or `previous_*` provenance fields.

## Review Queues (Total = 4,050)
1. **Tier 1 — Machine-Verified Examples (`tier_1_machine_verified_1050.csv` / `.xlsx` — `1,050` rows):**
   - `50` `arithmetic` division-by-zero checks + `500` `complex_reasoning` finite-model/logical proofs + `500` `multi_step_reasoning` arithmetic decomposition checks.
   - Deterministic answer or finite-model logic passed (`pending_label_answer_checks.jsonl`: `0` mismatches).
   - **Reviewer focus:** Confirm `proposed_intent_category`, `proposed_complexity_level`, `proposed_execution_pathway`, and whether `valid_alternative_pathways` (`["llm:medium+verify", "local-deterministic"]` on pure arithmetic multi-step problems) are operationally appropriate.
2. **Tier 2 — Safety & High-Risk Examples (`tier_2_safety_and_high_risk_100.csv` / `.xlsx` — `100` rows):**
   - `50` `high_risk` medication dosage safety queries + `50` `unsupported_current` live market quote disclosures.
   - **Reviewer focus:** Confirm conservative safety routing (`llm:advanced+verify` + disclaimer for `high_risk`; `unsupported-current` + `risk_level=low` disclosure for `unsupported_current`), refusing unverified guesses.
3. **Tier 3 — Open-Ended & Multimodal Examples (`tier_3_open_ended_and_multimodal_2900.csv` / `.xlsx` — `2,900` rows):**
   - `1,000` `factual` anchors, `500` `conversation` drafts, `500` `audio_transcription` LibriSpeech clips, `450` `chart_interpretation` PNG fixtures, `350` `ambiguous` (missing attachment/parameter + unified `incompatible_units` clarifications), `50` `document_summary`, and `50` `document_comparison`.
   - **Reviewer focus:** Verify factual stability, draft constraint compliance, visual chart legibility/extraction, speech transcript alignment, and `audio:local-whisper` corrected tool metadata (`preferred_model_or_tool=local-whisper`, `configured_underlying_model=whisper-tiny.en`).

## How to Complete Review (CSV or Excel `.xlsx`)
1. Open the `.xlsx` workbook (recommended — includes frozen headers, filter dropdowns, and validated decision picklists) or the `.csv` file.
2. Inspect `question`, `expected_answer`, `supporting_evidence`, `previous_*`, and `proposed_*` columns side by side.
3. Set **`reviewer_decision`** to one of:
   - **`APPROVE`**: Agree with all `proposed_*` labels and answer rubric. Set `human_approved` to `True`.
   - **`CORRECT`**: Disagree with one or more proposed labels; fill `corrected_intent`, `corrected_complexity`, `corrected_risk`, and/or `corrected_pathway`, add rationale in `reviewer_notes`, and set `human_approved` to `True` (once finalized).
   - **`REJECT`**: Example is invalid, unrealistic, or toxic beyond repair; explain why in `reviewer_notes` and keep `human_approved = False`.
4. Populate `reviewer_id` and `reviewed_at` before re-ingesting signed-off files offline.
