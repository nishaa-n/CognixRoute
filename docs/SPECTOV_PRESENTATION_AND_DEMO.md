# CognixRoute — SpectoV Final Presentation, Architecture & Live Demo Guide

> **Prepared**: 7 December 2026 | **Version**: `0.3.0` (`engine 3.0`) | **Live URL**: `http://127.0.0.1:5173` (`127.0.0.1:8000` API)

---

## 1. System Architecture Diagram

```mermaid
flowchart TD
    UI["React 19 + TypeScript Workspace\n(Overview · Studio · Traces · Benchmark Arena · Registry · KB · Adaptive Learning)"]
    API["FastAPI Backend + Session Auth\n(HTTP-only Session Cookie, Per-Owner SQLite, Rate Limits)"]
    ANALYZER["Hybrid Intent & Risk Analyzer\n(Attachment Modality · Multi-Tool Split · Deterministic Parsers · TF-IDF/LR · High-Risk Guard)"]
    PLANNER["Constraint-Driven DAG Planner\n(Hard Constraints: Modality, Budget, Deadline, Cost, Memory Cap + Profile Utility)"]
    DET["Local Deterministic & Tool Engine\n(Whitelisted AST Math · SymPy · Exact Fraction Units · CSV · Metadata · Local Whisper · Hybrid BM25/Hashed RAG)"]
    EXEC["Async DAG Executor\n(Parallel Nodes · Per-Attempt Reservation · Budget Guard · Failure Taxonomy · Bounded Escalation)"]
    PROV["Hardware-Aware Multi-Provider Layer\n(Ollama 8 GB M2 Lock + Gemini + Groq + OpenRouter :free · 429 Cooldowns)"]
    VER["Verification & Calibration Gate\n(Deterministic Recompute · Evidence Grounding · Cross-Model Verifier · Scoped LOCAL_ONLY Calibrator)"]

    UI --> API --> ANALYZER --> PLANNER --> EXEC
    PLANNER --> DET
    EXEC --> DET
    EXEC --> PROV
    EXEC --> VER
    VER -->|"Pass / Honest Uncertainty / Early Disclosure"| API
    VER -->|"Classified Failure & Budget Remaining"| PLANNER
```

---

## 2. Dynamic Routing & Recovery Workflow Diagram

```mermaid
flowchart LR
    REQ["User Request + Attachments + Budget"] --> MOD{"Missing Required\nAttachment or Input?"}
    MOD -->|"Yes"| CLAR["clarify / unsupported\n(0 Model Calls)"]
    MOD -->|"No"| LIVEQ{"Unsupported Live / Real-Time Query?"}
    LIVEQ -->|"Yes"| UNSUP["unsupported-current Disclosure\n(0 Model Calls)"]
    LIVEQ -->|"No"| DETQ{"Deterministic Tool or\nDocument / CSV Match?"}
    DETQ -->|"Math / Units / CSV / Meta"| TOOL["local-deterministic / local-csv / local-metadata\n-> Independent Recompute Proof"]
    DETQ -->|"Docs Attached"| RAG["rag-local-extractive / rag-local-calc\n-> Section Citations or Early Absent Disclosure"]
    DETQ -->|"Media Attached"| MM["vision:* (Qwen 2.5 VL / Gemini) or\naudio:local-whisper (faster-whisper tiny.en)"]
    DETQ -->|"Open-Ended / Reasoning / High-Risk"| LLM["llm:light / llm:medium / llm:advanced+verify"]
    TOOL & RAG & MM & LLM --> CHECK{"Assess Termination\n(Verified / Heuristic / Failed)"}
    CHECK -->|"Verified or Proportionate Heuristic"| DONE["Return Trace, Latency, Tokens, Est. Cost, DAG"]
    CHECK -->|"Classified Failure & Escalations Left"| REC["Recovery Policy\n(Exclude Model / Switch Extraction / Raise Tier)"]
    REC --> PLAN["Re-plan Next Feasible Route"]
    PLAN --> CHECK
```

---

## 3. Technologies Used

| Layer | Technologies |
|---|---|
| **Backend Runtime** | Python 3.12, FastAPI, Uvicorn, Pydantic, httpx, SQLite (`WAL` + per-owner session isolation) |
| **Deterministic Compute & Docs** | Python `ast` whitelisted evaluator (`numparse.py`, `mathtools.py`), `fractions.Fraction`, `sympy`, `pypdf`, `python-docx`, `openpyxl`, hybrid BM25 + corpus-fitted LSI + hashed-vector retrieval (`storage.py`, `evidence.py`) |
| **Local Models & Multimodal** | Ollama (`gemma3:1b` light, `qwen3.5:4b` medium, `gemma3:4b` verifier, `qwen2.5vl:3b` vision, `nomic-embed-text:latest` 768d embeddings), CPU `faster-whisper` (`tiny.en`) + `av`, hardware serialization lock (`local_scheduler.py`, `local_hardware.py`) |
| **Free-Tier Cloud Adapters** | Gemini Developer API, Groq OpenAI-compatible API, OpenRouter `:free` catalog-verified models (`FREE_TIER_ONLY=true`, explicit plan confirmation & key fingerprint checks) |
| **Frontend Workspace** | React 19, TypeScript, Vite, `@tanstack/react-query`, `@xyflow/react` (execution DAGs), `recharts` (charts), `katex` / `marked` (response rendering), Lucide icons |
| **Verification & Testing** | `pytest` (backend suite), `vitest` + Testing Library + `eslint` + `tsc -b` (frontend), Google Chrome via Playwright (`e2e/` + live verification suite) |

---

## 4. Training, Validation & Eligibility Methodology

1. **Production Runtime Classifiers & Policies**:
   - Runtime intent (`backend/app/intent.py`): Hybrid rule + attachment + deterministic parser + TF-IDF/LR classifier + unparsed-deterministic `high_risk` guard (`14/14 = 100.0%` on independent high-risk + benign boundary safety routing).
   - Active confidence calibration: `answer_calibration_local.json` (`LOCAL_ONLY`, `supported_intent_groups=["deterministic"]`, 90 train / 30 val / 24 test observations). Bounded strict numerical/deterministic proof leaves `deterministically_verified` (`1.0`), whereas non-deterministic LLM/RAG answers remain honestly labelled `model_verified`, `evidence_supported`, `arithmetic_verified`, `heuristic`, or `unverified` (`confidence_score = null`).
2. **Provisional Fused Classifiers (Offline Audited, Inactive)**:
   - Evaluated fusing local `nomic-embed-text:latest` (`768d`) embeddings, Word/Char TF-IDF, and structural context cues with `C` and class-weighting chosen strictly on validation splits (`scripts/improve_provisional_classifiers.py`):
     - `intent_v2`: **98.08%** validation (`261`), **97.67%** test (`257`), **97.70%** final (`87`), `100%` high-risk recall (`21/21`).
     - `CognixRoute_Training_7500.zip` `expected_execution_pathway`: improved test accuracy **74.19% -> 83.87%** (`74.66%` macro-F1; **93.97%** validation / `96.04%` macro-F1; **100.0%** on 14 independent high-risk/control checks). Remains `production_activated: false` below `95%` deployment criteria and while `4,050` labels await human review.
     - `risk_level`: **97.13%** validation (`66.17%` macro-F1), **100.0%** testing, **92.86%** `independent_high_risk_14`.
3. **Human Review Queue Preparation (Zero Automatic Approvals)**:
   - `scripts/prepare_human_review_queues.py` organized all **4,050** pending labels cleanly without auto-approval (`automatic_approvals: 0`, `human_approved_count: 0`):
     - Tier 1 (`queue_tier1_verified_answer_route_check.csv`): **1,050** deterministic-proof 0-mismatch cases awaiting reviewer route sign-off.
     - Tier 2 (`queue_tier2_safety_high_risk.csv`): **100** safety/high-risk prompts for expert review.
     - Tier 3 (`queue_tier3_open_ended_multimodal.csv`): **2,900** open-ended & multimodal cases.
4. **Provisional API Estimators & Runtime 9-Feature Graph Calibration (Strictly Gate-Blocked)**:
   - Phase 4 API estimators (`api_training_report.json`): `duration_ms` val MAE **640.85 ms** (vs `720.79 ms` prior); `tokens` resolved on `111` real completed calls with `0` zero-imputation (val MAE **101.12** vs `176.97` prior); `selection_correctness` val Brier **0.08425 < 0.08434**. All kept `active: false`.
   - Phase 5 non-deterministic 9-feature runtime graph calibration (`answer_calibration:HYBRID_FREE`, validation-only OOF selection -> single untouched test evaluation, `< 0.05` ECE gate enforced):
     - `v5` untouched test (`n=75`, `logreg_C5.0_raw`): val OOF ECE `0.02774`, untouched test ECE **0.09619** (Brier `0.11434 < 0.13466`).
     - `v6` untouched test (`178 train / 135 val / 94 test`, `logreg_C0.5_isotonic`): val OOF ECE **0.00787** (`brier 0.07941`), untouched test Brier **0.11458** (vs `0.21058` prior, **-45.6%**), **10-bin ECE 0.05700 (`5.70%`)**. Because `0.05700 >= 0.05`, `answer_calibration:HYBRID_FREE` remains **`active: false`**.

---

## 5. Measured Benchmark Results (`docs/results/final_benchmark_v4/`, 32 Balanced Zero-Leakage Cases)

| Mode & Phase | Adaptive Accuracy | Fixed Baseline Accuracy | Adaptive Mean Latency | Fixed Mean Latency | Adaptive P95 Latency | Fixed P95 Latency | Failures / Timeouts | External Cost |
|---|---|---|---|---|---|---|---|---|
| **LOCAL_ONLY · Cold** | **100.0% (32/32)** | 53.12% (17/32) | **338.81 ms** (med `8.86 ms`) | 1,219.43 ms (med `983.06 ms`) | **1,885.27 ms** | 3,128.05 ms | **0% / 0%** vs 6.25% / 0% | **$0.00** |
| **LOCAL_ONLY · Warm** | **100.0% (32/32)** | 53.12% (17/32) | **275.48 ms** (med `8.04 ms`) | 1,217.49 ms (med `821.19 ms`) | **1,572.55 ms** | 3,348.03 ms | **0% / 0%** vs 6.25% / 0% | **$0.00** |
| **HYBRID_FREE · Cold** | **100.0% (32/32)** (`29/32` verified) | 56.25% (18/32) (`0/32` verified) | **272.54 ms** (med `12.47 ms`) | 489.96 ms (med `499.53 ms`) | 1,242.20 ms (verified multi-step) | 741.78 ms (unverified / `15.62%` fail) | **0% / 0%** vs 15.62% / 0% | **$0.00 billed** (`$0.00202` est.) |
| **HYBRID_FREE · Warm** | **100.0% (32/32)** (`29/32` verified) | 62.50% (20/32) (`0/32` verified) | **249.36 ms** (med `12.04 ms`) | 523.36 ms (med `532.25 ms`) | 1,358.03 ms (verified multi-step) | 807.62 ms (unverified / `12.50%` fail) | **0% / 0%** vs 12.50% / 0% | **$0.00 billed** (`$0.00188` est.) |

- **Cloud calls avoided (lower bound)**: `27/32` (**84.38%**) in `LOCAL_ONLY` and `26/32` (**81.25%**) in `HYBRID_FREE`.
- **Routing correctness**: **100.0%** (`LOCAL_ONLY`), **96.88%** (`HYBRID_FREE`).

---

## 6. Key Innovations

1. **Dynamic Computational Graph Synthesis Instead of Single-Model Prompts**: Every request compiles a task-specific DAG (local tools, hybrid RAG + deterministic calculator chains, multimodal extractors, or multi-model verified LLM pipelines) selected via constraint feasibility and cost/latency/quality utility.
2. **Independent Verification & Honest Calibration Labels**: Deterministic paths independently recompute fractions, units, and roots (`confidence_score = 1.0`, `deterministically_verified`); uncalibrated LLM/RAG outputs explicitly report `confidence_score = null` rather than fabricating calibrated probabilities.
3. **Failure-Taxonomy Recovery vs Blind Retries**: Faults (`429` RPM vs RPD, invalid tool arguments, missing evidence, verification mismatch) alter the execution pathway (model exclusion, structured extraction -> deterministic tool recompute, or tier escalation) within hard `Budget` ceilings.
4. **Hardware-Aware M2 8 GB + Strict Free-Tier Isolation**: Cross-process accelerator lock, `<=1.5 GB` keep-alive tuned for low cold latency, Whisper `tiny.en` CPU audio, and `FREE_TIER_ONLY=true` pricing/catalog guards prevent unintended cloud billing.

---

## 7. SpectoV Compliance Checklist (Official `O1–O13`)

| ID | Official Requirement | Compliance Status | Verification Basis |
|---|---|---|---|
| **O1** | Dynamic choice of model | **Met** | `routing.plan` selects `local-deterministic`, `rag-local-*`, `llm:light/medium/advanced+verify`, `vision:*`, `audio:local-whisper` dynamically. |
| **O2** | Decide whether retrieval is needed | **Met** | `intent.py` + `storage.retrieve` skips retrieval on zero-doc factual/math prompts and triggers cited section retrieval when docs exist. |
| **O3** | Decide vision/audio processing | **Met** | MIME/attachment modality routing dispatches PNG/JPG to `vision:*` and WAV to `audio:local-whisper` (`faster-whisper`). |
| **O4** | Select external computational tools | **Met** | Whitelisted AST calculator, exact `Fraction` unit converter, CSV analyzer, and PDF/file metadata tools run locally at `0` model calls. |
| **O5** | Decide independent verification | **Met** | Complex/high-risk routes attach distinct-model cross-verification (`llm:advanced+verify`), while numeric routes run independent recomputation. |
| **O6** | Allocate computational budget | **Met** | `Budget(model_calls, tool_calls, escalations, seconds, max_cost)` enforces hard cutoffs (`Max model calls = 0` stops routes before provider calls). |
| **O7** | Determine termination | **Met** | Exact proofs terminate immediately; missing-evidence queries terminate at `rag-local-extractive`; high-risk enforces strict verification gates. |
| **O8** | Required dynamic architecture | **Met** | React Flow DAG visualizer + SQLite `traces` record real node dependencies, durations, models, and fallback revisions. |
| **O9** | At least 3 functioning components | **Met** | 9 logical components operational in `HYBRID_FREE` (8/9 in `LOCAL_ONLY`, `whisper-tiny.en` + `qwen2.5vl:3b` + Ollama active). |
| **O10** | Confidence estimation | **Scoped / Partial** | `answer_calibration:LOCAL_ONLY` active for `deterministic`; `HYBRID_FREE` 9-feature calibration (`5.70%` untouched `v6` ECE) kept `active: false` (`>= 0.05` gate). |
| **O11** | Cost and latency tracking | **Met** | Real per-attempt latency (`duration_ms`), token usage (`tokens`), zero local cost (`$0.00`), and list-price cloud estimates separated. |
| **O12** | Automatic escalation | **Met** | Sandbox fault injection (`invalid_tool_args`) & provider `429`/timeout recovery trigger bounded pathway changes and re-verification. |
| **O13** | Measured improvement over fixed pipeline | **Met (`final_benchmark_v4`)** | `100%` (32/32) vs `53.12%` (`LOCAL_ONLY`) and `56.25%/62.50%` (`HYBRID_FREE`), cutting `LOCAL_ONLY` mean latency by `72%–77%` (`338.81 / 275.48 ms` vs `1,219.43 / 1,217.49 ms`). |

---

## 8. Remaining Experimental Calibration & Classifier Limitations

- **Runtime 9-Feature Graph Answer Calibration (`HYBRID_FREE`)**: Untouched `v6` test achieved a 45.6% Brier improvement (`0.11458` vs `0.21058` prior) and reduced 10-bin ECE from `8.043%` (`v3`) -> `5.700%` (`v6`), yet still exceeds `< 0.05`, so `answer_calibration:HYBRID_FREE` remains **`active: false`**. Non-deterministic confidence scores are never fabricated.
- **Unapproved External 7,500 Labels**: All **4,050** pending labels retain `human_approved_count = 0` across the three tiered human review CSV queues (`1,050 / 100 / 2,900`).
- **Provisional Classifier Artifacts**: Both `experimental_colab/models.json` and improved `expected_execution_pathway` (`83.87%` test accuracy, `74.66%` macro-F1) remain **`production_active: false`** below 95% global activation criteria.
- **Hardware & Multimodal Scope**: 8 GB unified memory serializes Ollama calls cleanly (avoiding OOM), with cold `qwen2.5vl:3b` first-load around `~24–32s`; audio transcription runs locally on CPU via `faster-whisper-tiny.en`. No live camera detection or video analysis exists or was added.

---

## 9. Live SpectoV Demonstration Sequence (<= 5 Minutes)

Pre-check: Ensure `http://127.0.0.1:5173` is running (`.venv/bin/python -m scripts.dev`), `Execution mode = Live mode`, `Inference provider = Hybrid · free providers`, `sample_company_policy.pdf` uploaded in **Knowledge Base**, and fixtures ready in `datasets/samples/`.

| Time | Page | Action / Input | Verified Highlight to Narrate |
|---|---|---|---|
| **0:00–0:30** | **Overview & Registry** | Show component health (`9/9`) & Overview cards | All latencies, token totals, and costs are pulled directly from executed SQLite traces—never seeded. |
| **0:30–1:00** | **Inference Studio (Math)** | `Calculate (420 + 180) * 5.` | Executes via `local-deterministic` in `< 55 ms`, `0` model calls, `3,000`, `Deterministically verified` (`1.0`). |
| **1:00–1:30** | **Inference Studio (Text)** | `What does HTTP stand for in computer networking?` | Routes to LLM, records real tokens & estimated cost, honestly labels confidence (`heuristic`, no fake `%`). |
| **1:30–2:15** | **Studio (PDF RAG + Early Stop)** | Select `sample_company_policy.pdf` -> 1) `compute the annual professional certification reimbursement for 10 employees` -> 2) `what is the CEO's personal yacht allowance?` | 1) `rag-local-calc` quotes exact `p. 2` policy sentence and computes `₹1,85,000.00`; 2) terminates early on absent evidence without hallucination. |
| **2:15–3:05** | **Studio (CSV, Vision, Audio)** | Attach `sample_sales.csv` (`total Sales?`), `sample_chart.png` (`four bars + total`), `public_jfk.wav` (`Transcribe`) | Demonstrates `local-csv` (`90,000`, `~12 ms`), `vision` + arithmetic check (`120+180+90+210 = 600`), and CPU `faster-whisper` (`1.3 s`). |
| **3:05–3:45** | **Budget & Escalation** | 1) Set `Max model calls = 0` on `"Explain why DNS uses caching."` -> 2) Restore `6`, switch to `Sandbox`, inject `Invalid tool arguments` on `Calculate 14 * 15.` | Proves hard budget enforcement (`no_feasible_route`) and automatic failure recovery (`210` verified via revised pathway). Switch back to `Live mode`. |
| **3:45–4:25** | **Benchmark Arena & Traces** | Inspect Execution Graph + show `spectov_fresh_benchmark.csv` paired result | Side-by-side identical-case comparison & saved per-trace React Flow DAGs. |
| **4:25–5:00** | **Adaptive Learning** | Show `LOCAL_ONLY: active` (`deterministic`) vs `HYBRID_FREE: inactive` & `4,050` pending labels | Shows strict ML governance: experimental models stay inactive whenever `< 0.05` ECE or review gates remain unmet. |

---

## 10. Live Restarted Application Verification Evidence (`17/17 PASS`)

Verified live against restarted `http://127.0.0.1:5173` -> `http://127.0.0.1:8000` in real Chrome (`scripts/verify_live_ui_spectov.mjs`, output in `docs/results/spectov_live_ui_verification.json`, screenshots in `docs/screenshots/spectov_final/`):

| Verified Flow | Route / Feature Exercised | Observed Latency | Tokens / Attempts | Confidence / Status |
|---|---|---|---|---|
| **Auth & Overview** | Registration, Overview, Sign-out, Re-login (`17` persisted runs) | `7.0 ms` UI median | `7,186` observed | Session persisted across auth cycle |
| **Model Registry** | 9 cards & `/api/registry` cross-check | — | — | 9/9 cards rendered with live quota/health |
| **Adaptive Learning** | Gate & status audit via `/api/learning/*` | — | — | `LOCAL_ONLY: active`, `HYBRID_FREE: null`, `experimental: false`, `4,050` pending |
| **Knowledge Base PDF** | Uploaded `sample_company_policy.pdf` + retrieve `"probation period"` | — | — | Retrieved exact `"90 days"` evidence chunk |
| **Studio · Text Factual** | `"What does HTTP stand for in computer networking?"` | `1,337.08 ms` | `911` / `2` calls | `heuristic` (`confidence_score = null`), graph rendered |
| **Studio · Math** | `"Calculate (420 + 180) * 5."` -> `3,000` | `5.08 ms` | `0` / `0` calls | `deterministically_verified` (`1.0`), 4-node DAG |
| **Studio · Reasoning** | `"If all Rons are Rans and no Rans are Rens..."` -> `no` | `1,952.33 ms` | `890` / `2` calls | `heuristic` (`confidence_score = null`), graph rendered |
| **Studio · PDF Grounded Calc** | Policy cert reimbursement × 10 -> `₹1,85,000.00` | `24.29 ms` | `0` / `0` calls | `deterministically_verified` (`1.0`), `p. 2` citation |
| **Studio · Early Termination** | Policy absent-fact `"CEO's personal yacht allowance?"` | `53.38 ms` | `0` / `0` calls | `unverified`, `"does not contain"` early disclosure |
| **Studio · CSV Tool** | `sample_sales.csv` total Sales -> `90,000` | `6.20 ms` | `0` / `0` calls | `deterministically_verified` (`1.0`), `local-csv` |
| **Studio · Image Vision** | `sample_chart.png` values (`120, 180, 90, 210`) & sum | `34,510.10 ms` | `1,350` / `2` calls | `arithmetic_verified` (`vision:medium`) |
| **Studio · Audio Whisper** | `public_jfk.wav` local transcription | `1,499.74 ms` | `0` / `0` calls | `heuristic` (`audio:local-whisper`) |
| **Studio · Budget Guard** | `Max model calls = 0` on `"Explain why DNS uses caching."` | `108.61 ms` | `0` / `0` calls | `no_feasible_route` (`needs 1 model calls > budget 0`) |
| **Studio · Auto Escalation** | Sandbox + `invalid_tool_args` on `"Calculate 14 * 15."` -> `210` | `49.94 ms` | `0` / `1` call | `deterministically_verified` (`1.0`, `llm-extract:light+local`) |
| **Benchmark Arena (Live)** | Fresh `spectov_fresh_benchmark.csv` (`8/8` executed) | Adaptive `1,690.69 ms` / Fixed `641.72 ms` (`matched 7.15 ms` vs `585.67 ms`) | Live runs | Both `50.0%` under strict plain-string CSV match (math & unit deterministic exact; 2 LLM answers semantically right yet verbose) |

