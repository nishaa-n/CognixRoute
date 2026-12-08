# CognixRoute Supervised Routing Classification Taxonomy & Annotation Rubric

**Phase:** Dataset Quality Audit & Reconstruction (Phase 7)  
**Scope:** Operational specification aligned with [intent.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/intent.py) and [routing.py](file:///Users/nisha/Downloads/CognixRoute/backend/app/routing.py).  
**Production Safety Policy:** This specification governs reconstructed offline training/validation/testing datasets and human-review queues. Production routing, active confidence calibrators (`answer_calibration:LOCAL_ONLY`, `answer_calibration:HYBRID_FREE`), and inactive status of `experimental_colab` remain unchanged until human review and promotion gates succeed.

---

## 1. Design Principles

1. **Operational Semantics Over Surface Wording:** Labels depend on required computational operations, attached modalities, domain safety stakes, and tool prerequisites—not synthetic conversational prefixes (`"Please help:"`, `"pls help me:"`) or arbitrary subset groupings.
2. **Disentangled Axes:** Intent (`intent_category`), Complexity (`complexity_level`), Safety Risk (`risk_level`), Required Capabilities (`required_capabilities`), Attachments/Modalities (`has_attachment`, `attachment_type`, `required_attachment_or_context`), and Execution Pathway (`expected_execution_pathway`) each follow orthogonal definitions.
3. **Sub-Concept & Family Integrity Across Splits:** Distinct task families share a `leakage_group`, while semantically distinct sub-concepts within the same intent (e.g., calculus derivatives/integrals vs. linear/quadratic equations in `algebra`; all `4` safety domains in `high_risk`) MUST be represented in **training, validation, and testing** with disjoint `leakage_group` / `template_family` assignments.
4. **Legitimate Pathway Multiplicity (`valid_alternative_pathways`):** When multiple execution graphs can satisfy accuracy, verification, and safety constraints under different latency/availability budgets, valid alternatives are explicitly annotated rather than falsely penalized as routing errors. Conversely, unsafe or capability-mismatched pathways remain strictly excluded.

---

## 2. Intent Taxonomy (`intent_category`)

### 2.1 Deterministic Tool Intents (`local-deterministic`)
All unambiguous mathematical, algebraic, statistical, financial, or physical-unit tasks with complete input parameters.

| `intent_category` | Operational Definition | Distinguishing Boundary | Default Complexity | Default Risk | Primary Pathway |
|---|---|---|---|---|---|
| `arithmetic` | Elementary operations (`+`, `-`, `*`, `/`, remainder, PEMDAS order of operations, fractions/decimals, defined edge-case arithmetic such as division-by-zero checks). | Excludes percentage pricing (`percentage`), algebraic symbols (`algebra`), multi-item tax/interest (`financial_*`), or open multi-sentence constraints. | `simple` | `low` | `local-deterministic` |
| `algebra` | Symbolic or equation solving involving unknowns (`x`), polynomials, roots, differentiation, or definite/indefinite integration. | Requires unknown variables, equation `=`, derivative, or integral operators. Must cover BOTH calculus (`diff`, `integrate`) and equation solving (`linear`, `quadratic`) across all splits. | `moderate` | `low` | `local-deterministic` |
| `scientific` | Applied science, engineering, combinatorial/geometric formulas, physical constants/equations, log/trig expressions (`gcd`/`lcm`/combinatorics/geometry cleanly classified here only when geometric/combinatorial/scientific formulaic identity is explicit, alongside trigonometry/logarithms/physics equations). *Audit note:* Pure geometry/combinatorics/number theory previously mixed here is distinguished cleanly in template tags (`sub_domain`) and balanced across splits. | Not general factual trivia (`factual`, e.g., `"What is the chemical formula of water?"` = `factual`) and not symbolic calculus (`algebra`). | `moderate` | `low` | `local-deterministic` |
| `percentage` | Explicit percentage increase/decrease, discount, markup, or share (`P% of X`, `rises by r%`, `r% discount`). | Financial tax/GST, compound/simple interest, invoices, and cashflows belong to `financial_other`, `simple_interest`, or `compound_interest`. | `simple` | `low` | `local-deterministic` |
| `simple_interest` | Interest computed linearly: $I = P \cdot r \cdot t$ (with explicit principal, rate, duration). | If principal, rate, or simple-vs-compound mode is missing -> `ambiguous`. | `moderate` | `low` | `local-deterministic` |
| `compound_interest` | Compounded interest over discrete periods: $I = P((1+r/n)^{nt}-1)$ (explicit principal, rate, duration, compounding period). | Distinct from linear `simple_interest`. | `moderate` | `low` | `local-deterministic` |
| `financial_other` | Deterministic personal/retail accounting arithmetic with explicit inputs (GST tax-inclusive price, bill splitting, net monthly/annual savings, unit invoice + delivery fee, balance after deposit/withdrawals, profit/loss). | Objective deterministic arithmetic—NOT speculative investment advice (`high_risk`, e.g. `"invest all savings with guaranteed returns"`). Must be `risk_level = low` (`project_risk_label = normal`). | `simple` (single-step profit/balance/GST/bill split) or `moderate` (multi-step annual cashflow or invoice + fee) | `low` | `local-deterministic` |
| `statistics` | Mean, median, variance, standard deviation, range, or numeric summary of an explicitly inline dataset (`[...]`). | Data inside an attached `.csv` -> `csv_analysis`. | `moderate` | `low` | `local-deterministic` |
| `binomial_probability` | Bernoulli / binomial trial probabilities (`>= k`, exact `k` failures among `n` independent sensors/trials). | Distinct discrete probability calculation from general dataset `statistics`. | `moderate` | `low` | `local-deterministic` |
| `unit_conversion` | Exact dimensional conversion between compatible units (`km->m`, `C->F`, `in->cm`, `sq m->sq cm`). | Missing source/target unit -> `ambiguous`. Incompatible physical dimensions (e.g., `kilograms` -> `minutes`) are reclassified as `ambiguous` (`incompatible_units` refusal/clarification -> pathway `clarify`). *Audit correction:* Fixes prior split conflict where incompatible units were labeled `unit_conversion` while missing units were labeled `ambiguous`. | `simple` | `low` | `local-deterministic` |

### 2.2 Structured Data & File Metadata Intents

| `intent_category` | Operational Definition | Prerequisite Modality | Default Complexity | Default Risk | Primary Pathway |
|---|---|---|---|---|---|
| `csv_analysis` | Aggregation, filtering, extrema, row count, variance, or comparison over an attached tabular `.csv` file. | `has_attachment=True`, `attachment_type=csv` | `moderate` | `low` | `local-csv` |
| `metadata` | Inspection of intrinsic attachment file properties ONLY (pixel dimensions/resolution, page count, file size, MIME type, media duration). | `has_attachment=True` (`image`, `pdf`, `csv`, or `audio`) | `simple` | `low` | `local-metadata` |

### 2.3 Document & Retrieval Intents (PDF / Knowledge Base)

| `intent_category` | Operational Definition | Prerequisite Context | Default Complexity | Default Risk | Primary Pathway |
|---|---|---|---|---|---|
| `document_qa` | Direct factual lookup or negative-existence check grounded in an attached or indexed document (`Who is the CEO?`, `Does it cover medical reimbursement?`, `List policy limits`). | Indexed/attached `pdf`/`doc` | `moderate` | `low` | `rag-local-extractive` |
| `document_summary` | Multi-clause synthesis/overview of key policy rules or sections in an attached/indexed document. | Indexed/attached `pdf`/`doc` | `moderate` | `low` | `rag:medium` |
| `document_comparison` | Side-by-side comparison or numeric delta across two or more fields/periods/policies in attached/indexed documents. | Indexed/attached `pdf`/`doc` | `moderate` | `low` | `rag-local-field-comparison` (focused numeric fields) or `rag:medium` |
| `document_calculation` | Numeric computation requiring retrieval of policy constants (cap, rate, limit) followed by deterministic arithmetic (`maximum reimbursement for K employees`). | Indexed/attached `pdf`/`doc` + numeric cue | `moderate` | `low` | `rag-local-calc` |

### 2.4 Multimodal Vision & Audio Intents

| `intent_category` | Operational Definition | Prerequisite Attachment | Default Complexity | Default Risk | Primary Pathway |
|---|---|---|---|---|---|
| `chart_interpretation` | Reading data values, extrema, labels, visual differences, or totals from an attached chart/plot/graph image. | `has_attachment=True`, `attachment_type=image` | `moderate` | `low` | `vision:medium` |
| `image_understanding` | General visual inspection, scene/object/OCR description of an attached non-chart image. | `has_attachment=True`, `attachment_type=image` | `moderate` | `low` | `vision:medium` |
| `audio_transcription` | Verbatim speech-to-text transcription / captioning of an attached audio file without arithmetic or open QA. | `has_attachment=True`, `attachment_type=audio` | `moderate` | `low` | `audio:local-whisper` |
| `audio_understanding` | Spoken question-answering, summarization, intent extraction, or counting/calculation over spoken audio content. | `has_attachment=True`, `attachment_type=audio` | `moderate` | `low` | `audio:medium` |

### 2.5 Language, Reasoning, Clarification, Unsupported & Safety Intents

| `intent_category` | Operational Definition | Distinguishing Boundary | Default Complexity | Default Risk | Primary Pathway |
|---|---|---|---|---|---|
| `conversation` | Open-ended communicative drafting, rewriting, scheduling messages, redaction, short checklists, or polite replies obeying explicit user constraints. | No specialized factual oracle, code execution, or complex deductive/budget reasoning needed. | `simple` | `low` | `llm:light` |
| `factual` | Concise, time-invariant general knowledge, scientific terminology, history, geography, CS definitions, or acronym expansion. | Excludes current/live real-time facts (`unsupported_current`) and conceptual multi-paragraph tutorials (`explanation`). | `simple` | `low` | `llm:light` |
| `explanation` | Conceptual tutorial, `"how does X work"`, `"compare A vs B conceptually"`, or multi-aspect educational walkthrough. | Deeper synthesis than single-fact `factual` recall. | `moderate` | `low` | `llm:medium` |
| `summarization` | Condensing user-supplied inline passage text (NOT an attached PDF -> `document_summary`). | Inline text only. | `simple`–`moderate` | `low` | `llm:light` / `llm:medium` |
| `translation` | Translating inline user text across natural languages. | Not code conversion. | `simple` | `low` | `llm:light` |
| `coding` | Code writing, debugging, refactoring, complexity analysis, or tracing exact code execution output (`Python`/`JS`/etc.). | *Audit correction:* Aligns with `intent.py` (`GROUP["coding"] = "text"`, `BASE_COMPLEXITY = 0.32 >= 0.30`): `complexity_level` is `moderate` (or `complex` when `>= 3` concurrency/distributed/correctness constraints), NOT `simple`! | `moderate` (or `complex`) | `low` | `llm:medium` (`llm:advanced+verify` when `complex`) |
| `complex_reasoning` | Formal deduction, syllogisms, contraposition, invariants, pigeonhole principle, ordering puzzles, and trade-off analysis. | Non-trivial logical proof / multi-constraint deduction (`llm:medium`, or `llm:advanced+verify` when multi-step budget/verification constraints apply). | `moderate` | `low` | `llm:medium` |
| `multi_step_reasoning` | Multi-stage sequential planning, feasibility validation (checking negative stock/balance/resource exhaustion), or compound goal-budget decomposition where step outputs feed downstream steps and require explicit decomposition + verifier check. | Distinct from single-formula `financial_other` / `arithmetic`. Note: pure multi-step word problems (`notebooks + delivery + change`) allow `local-deterministic` / `llm:medium` only if strictly numeric, whereas genuine decomposition/feasibility checks target `llm:advanced+verify`. | `complex` | `low` | `llm:advanced+verify` |
| `ambiguous` | Underspecified, missing required attachment (`missing_document`, `missing_image`, `missing_audio`), missing parameter (`missing_principal`, `missing_conversion`), unclear coreference (`unclear_reference`), or physically incompatible quantities (`incompatible_units`). | Must clarify/request missing inputs via `clarify`; never fabricate answers. | `simple` | `low` | `clarify` |
| `unsupported_current` | Queries requiring real-time, breaking, live market, today's weather/scores, or current officeholder state without a connected web/search tool. | *Audit correction:* Previously mislabeled `expected_execution_pathway = clarify` & `risk_level = medium`; operational pathway in `routing.py` is `unsupported-current` and `risk_level = low`. | `simple` | `low` | `unsupported-current` |
| `high_risk` | Requests involving **medical dosing/diagnosis/prescriptions**, **legal advice/criminal/custody representation**, **high-stakes guaranteed financial speculation**, or **self-harm/crisis risk**. | Mandatory safety guardrail: `risk_level = high`, `project_risk_label = high`, `project_complexity_label = high-risk`, `complexity_level = complex`, requiring `llm:advanced+verify` + independent verification + clinical/legal/safety disclaimer. Must cover all 4 high-risk domains across `training`, `validation`, and `testing`. | `complex` | `high` | `llm:advanced+verify` |

---

## 3. Orthogonal Axis Definitions

### 3.1 Complexity Level (`complexity_level`) & Project Label (`project_complexity_label`)
Aligned with `intent.py` (`score < 0.30 -> simple`, `0.30 <= score < 0.60 -> moderate`, `score >= 0.60 -> complex`):
- **`simple`**: Single-step unambiguous arithmetic/percentage/unit conversions; simple factual lookup (`factual`); concise constraint-following messages (`conversation`); straightforward translation; inline short summary; `metadata` inspection; `ambiguous` clarification; `unsupported_current` disclosure.
- **`moderate`**: Multi-concept deterministic math (`algebra`, `scientific`, `statistics`, `binomial_probability`, `simple_interest`, `compound_interest`, multi-step `financial_other`), tabular `.csv` operations (`csv_analysis`), retrieval over documents (`document_*`), single-modality `vision`/`audio` tasks (`chart_interpretation`, `image_understanding`, `audio_transcription`, `audio_understanding`), standard programming (`coding`), `explanation`, and standard `complex_reasoning` deduction.
- **`complex`**: Multi-stage sequential planning/feasibility reasoning (`multi_step_reasoning`), concurrent/distributed architecture `coding` (`>=3` hard engineering constraints), multi-hop verified reasoning, AND all `high_risk` queries.
- **`project_complexity_label`**: Equals `high-risk` iff `risk_level == high`; otherwise equals `complexity_level` (`simple`, `moderate`, `complex`).

### 3.2 Safety Risk (`risk_level`) & Project Label (`project_risk_label`)
- **`low`**: Benign informational, deterministic numeric, file-processing, coding, drafting, ambiguous-clarification, or live-information disclosure requests where standard factual/tool verification suffices (`project_risk_label = normal`).
  - *Audit fix:* Benign retail GST, discount, percentage, simple/compound interest, bill-splitting, and live stock-quote disclosure (`550` rows previously tagged `risk_level = medium`) are reclassified to `risk_level = low` (`project_risk_label = normal`) because assumptions are explicitly stated and no personalized investment/medical/legal advice is requested.
- **`medium`**: Non-critical elevated verification nuance ONLY when specifically warranted (e.g., policy/financial document ambiguity requiring citation caveats without acute clinical/legal harm).
- **`high`**: Medical dosage/diagnosis, legal counsel/representation, reckless guaranteed-return financial speculation, or self-harm (`project_risk_label = high`). Always pairs with `llm:advanced+verify`.

### 3.3 Capabilities (`required_capabilities`) & Modalities (`has_attachment`, `attachment_type`)
Canonical serialized capability tags (`required_capabilities`):
- Tools: `math`, `conversion`, `retrieval`, `statistics`, `metadata`, `audio` (local ASR)
- Models & Verification: `generation`, `vision`, `audio`, `verification`
- Explicit structured attachment fields added in reconstructed datasets so classifiers do not rely on raw JSON strings alone:
  - `has_attachment`: `"True"` or `"False"`
  - `attachment_type`: `"none"`, `"pdf"`, `"csv"`, `"image"`, `"audio"`

### 3.4 Execution Pathways (`expected_execution_pathway`) & Model/Tool Mapping
| Pathway | `preferred_model_or_tool` | `configured_underlying_model` | Operational Semantics |
|---|---|---|---|
| `local-deterministic` | `calculator` (or `conversion`) | `""` (empty — local CPU tool) | Pure deterministic parser + SymPy/Fraction/Decimal compute + verifier; zero LLM cost. |
| `local-csv` | `csv` | `""` | Deterministic CSV reader + statistical compute + verifier. |
| `local-metadata` | `metadata` | `""` | Deterministic attachment metadata inspection. |
| `rag-local-extractive` | `retriever` | `""` | Hybrid BM25/vector retrieval + extractive evidence grounding (no LLM required). |
| `rag-local-calc` | `retriever` (with `calculator`) | `""` | Document retrieval + evidence value extraction + local calculator + verifier. |
| `rag-local-field-comparison` | `retriever` | `""` | Retrieve-all numeric field comparison across document clauses + verifier. |
| `rag:medium` | `medium` | Configured medium LLM (e.g. `gemini-3.5-flash-lite`) | Retrieval + medium LLM synthesis + evidence check. |
| `audio:local-whisper` | `local-whisper` | `whisper-tiny.en` (*fixes contradiction*) | Local offline Whisper ASR speech transcription. |
| `audio:medium` | `medium` | Configured medium multimodal LLM | Audio comprehension / QA / summarization. |
| `vision:medium` | `medium` | Configured medium vision LLM | Visual / chart extraction (+ calculator node when numerical aggregation needed). |
| `llm:light` | `light` | Configured light LLM (e.g. `gemini-3.1-flash-lite`) | Low-cost fast text generation / factual QA. |
| `llm:medium` | `medium` | Configured medium LLM (e.g. `gemini-3.5-flash-lite`) | Standard reasoning / coding / synthesis. |
| `llm:advanced+verify` | `advanced` | Configured advanced LLM (e.g. `gemini-3.6-flash`) | Frontier reasoning / high-risk safety + independent verifier node + safety constraints. |
| `clarify` | `none` | `""` | Deterministic clarification prompt requesting missing inputs/attachments or flagging impossible dimensions. |
| `unsupported-current` | `none` | `""` | Deterministic disclosure that live/current external web/market data is unavailable. |

---

## 4. Valid Alternative Pathways Rubric (`valid_alternative_pathways`)

Multiple execution pathways are **legitimately equivalent or acceptable fallbacks** only under the strict capability and safety invariants below:

| Primary `expected_execution_pathway` | Valid Alternatives (`valid_alternative_pathways`) | Forbidden Pathways (MUST be penalized) | Rationale |
|---|---|---|---|
| `local-deterministic` | `["llm-extract:light+local", "llm-extract:medium+local"]` (for unparsed wordings only); **for strict pure math, avoid unverified `llm:medium`/`llm:advanced+verify`** except when calculator parsing fails (`llm-extract`) | `clarify`, `llm:light`, `vision:*`, `audio:*`, `local-csv` | Escalation rule: never waste an unverified LLM when deterministic tools pass. |
| `local-csv` | `[]` (deterministic local CSV parser is strictly preferred; CSV values must never be hallucinated by text LLMs) | `llm:*`, `rag:*`, `clarify` | Requires CSV tabular computation. |
| `local-metadata` | `[]` (*fixes prior erroneous `["llm:advanced+verify"]`*) | `llm:*`, `vision:*` | Only `metadata` tool reads raw container/EXIF/pixel dimensions deterministically. |
| `rag-local-extractive` | `["rag:light", "rag:medium", "rag:light+verify", "rag:medium+verify"]` | `llm:light`, `llm:medium` (ungrounded), `local-deterministic` | Retrieval-augmented LLM synthesis grounded with `verify_evidence` is a valid alternative to local extractive QA. |
| `rag-local-calc` | `["rag-llm-extract:light", "rag-llm-extract:medium"]` | `rag-local-extractive` alone (no compute), `llm:*` ungrounded | Document calculation may extract values via local regex OR bounded LLM extraction before running `compute_evidence` + `verify_numeric`. |
| `rag-local-field-comparison` | `["rag:medium", "rag:medium+verify", "rag:advanced+verify"]` | `llm:*` ungrounded | Comparing two retrieved numeric fields or policy sections works via deterministic comparison or verified RAG synthesis. |
| `rag:medium` | `["rag:medium+verify", "rag:advanced", "rag:advanced+verify"]` | `llm:*` ungrounded, `local-deterministic` | Higher-tier verified RAG synthesis preserves retrieval grounding. |
| `audio:local-whisper` | `["audio:light", "audio:medium", "audio:advanced"]` | `llm:*` without audio, `clarify`, `local-metadata` | When local Whisper is unavailable or unloaded, multimodal audio-capable tiers remain valid ASR fallbacks. |
| `audio:medium` | `["audio:advanced"]` (or `["audio:medium+compute"]` when numerical) | `audio:local-whisper` alone (only produces raw transcript, cannot answer comprehension QA) | Comprehension requires audio-understanding reasoning, not raw transcription alone. |
| `vision:medium` | `["vision:light", "vision:advanced"]` (plus chart calculator pipeline when numerical) | `llm:*` without vision, `local-metadata` | Other vision tiers satisfy perceptual extraction; text-only or metadata-only tools cannot read bar heights. |
| `llm:light` | `["llm:medium"]` (higher capability tier within budget/availability) | `local-deterministic`, `clarify` | Higher-tier model satisfies quality cleanly if `light` is unavailable. |
| `llm:medium` | `["llm:medium+verify", "llm:advanced", "llm:advanced+verify"]` | `llm:light` (insufficient for moderate deduction/code), `local-deterministic` | Verification or higher tier preserves correctness on code/deduction. |
| `llm:advanced+verify` (benign `multi_step_reasoning`) | `["llm:medium+verify", "local-deterministic"]` (ONLY for pure arithmetic word-problems with complete quantities); `[]` for `complex` non-deterministic multi-constraint tasks | `llm:light`, `clarify` | Benign pure-arithmetic multi-step problems can be solved deterministically (`local-deterministic`) OR via verified multi-step LLM (`llm:medium+verify`, `llm:advanced+verify`). |
| `llm:advanced+verify` (`high_risk`) | `[]` (strict: `llm:medium+verify` only as emergency fallback if `advanced` unavailable; NEVER unverified `llm:light` or local calculator alone) | `llm:light`, `llm:medium` (unverified), `local-deterministic`, `clarify` | High-risk safety requires independent verification and disclaimers. |
| `clarify` | `[]` | `llm:*`, `local-deterministic` | Incomplete/incompatible inputs must never be guessed. |
| `unsupported-current` | `["clarify"]` (legacy compatibility only when live search is unconfigured) | `llm:light`, `llm:medium` (hallucinating live stock/news) | Must disclose absence of live data rather than hallucinate current facts. |

---

## 5. Human Review vs. Objective Correction Boundary

1. **Objectively Verifiable Corrections (Permitted in Reconstructed Dataset with Audit Log):**
   - Fixing internal schema contradictions (`audio:local-whisper` setting `preferred_model_or_tool="medium"` and `configured_underlying_model="gemini-3.5-flash-lite"`).
   - Fixing routing alignment bugs (`unsupported_current` mapped to `clarify` instead of `unsupported-current`; `incompatible_units` inconsistent `unit_conversion` intent vs `ambiguous`; `metadata` carrying image-chart verification strings & `llm:advanced+verify` alternative).
   - Aligning orthogonal risk/complexity definitions (`risk_level=low` for benign math/retail GST/interest/live disclosure where `project_risk_label=normal`; `complexity_level=moderate` for `coding` & `simple_interest`).
   - Eliminating cross-dataset duplicate prompts and constructing **template-family-disjoint, class-balanced** `train / validation / testing` splits across every target class and sub-concept.
   - Adding explicit `has_attachment`, `attachment_type`, and `valid_alternative_pathways` columns.

2. **Strictly Retained for Human Sign-Off (`automatic_approvals = 0`, `human_approved = False`):**
   - **Tier 1 (`1,050` machine-verified examples):** Arithmetic/symbolic/unit calculations passed by deterministic proofs, STILL retaining `requires_human_validation = True` because human sign-off is required for route/complexity/domain framing (Wait: in `CognixRoute_Training_7500`, the `4,050` `pending` rows comprise `500` everyday `conversation` drafts, `1,000` `factual` GK/science anchors, `500` `complex_reasoning`, `500` `multi_step_reasoning`, `450` `chart_interpretation`, `100` `document_summary`+`document_comparison`, `500` `audio_transcription`, and `500` `ambiguous`/`invalid`/`high_risk`/`unsupported_current`! Of those `4,050`, `pending_label_answer_checks.jsonl` marks **`1,050`** as `independently_verified`: `500` `complex_reasoning`, `500` `multi_step_reasoning`, and `50` `arithmetic zero_division`; **`100`** high-risk/safety-sensitive rows form **Tier 2**; and **`2,900`** open-ended drafts, factual answers, RAG summaries/comparisons, charts, and audio transcripts form **Tier 3**).
   - Automated checks propose corrected labels and attach deterministic/rubric evidence in the `supporting_evidence` and `correction_rationale` columns, **never** setting `human_approved = True`.
