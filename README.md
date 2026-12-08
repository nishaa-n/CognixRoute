# CognixRoute

**Cognitive Intelligence and Execution**

## Project overview

CognixRoute is a local-first AI orchestration application that builds a computational execution graph for each request. It combines deterministic tools, document retrieval and eligible language models, then records the route, verification evidence, latency, tokens and estimated API cost.

The project includes a React workspace, a FastAPI execution engine, persistent account-owned data, multi-provider failover and deployment-gated adaptive learning. Mathematical and analytical requests can finish entirely on local tools. Language tasks use available model roles rather than assuming one provider is always operational.

> **Evidence boundary:** the measurements below describe specific saved evaluations. Classification accuracy, answer task success, routing correctness and calibration error measure different things. None establishes universal correctness or current provider availability.

## Contents

- [Project overview](#project-overview)
- [Problem and proposed solution](#problem-and-proposed-solution)
- [Core features](#core-features)
- [End-to-end inference workflow](#end-to-end-inference-workflow)
- [Technology stack](#technology-stack)
- [Intelligent routing and provider failover](#intelligent-routing-and-provider-failover)
- [Deterministic tool execution](#deterministic-tool-execution)
- [Confidence estimation and response verification](#confidence-estimation-and-response-verification)
- [Knowledge base and RAG](#knowledge-base-and-rag)
- [Adaptive learning and training methodology](#adaptive-learning-and-training-methodology)
- [Real-time performance monitoring](#real-time-performance-monitoring)
- [Adaptive versus fixed benchmarking](#adaptive-versus-fixed-benchmarking)
- [Performance metrics and validation results](#performance-metrics-and-validation-results)
- [Technical innovation and applications](#technical-innovation-and-applications)
- [Installation and configuration](#installation-and-configuration)
- [Repository structure](#repository-structure)
- [Testing and validation](#testing-and-validation)
- [Current limitations](#current-limitations)
- [Future enhancements](#future-enhancements)

## Problem and proposed solution

A fixed model pipeline spends language-model resources even when a calculation, structured-data operation or extractive lookup would be sufficient. It also ties execution to the availability of its configured model and can obscure how an answer was produced.

CognixRoute addresses this by separating request analysis, graph planning, execution and verification:

| Engineering problem | Implemented response |
|---|---|
| Unnecessary model calls | Deterministic parsing and local computation for supported operations |
| Different tasks require different components | Candidate dependency graphs combining tools, retrieval, models and checks |
| Quota exhaustion or unavailable providers | Availability checks, bounded retries, cooldowns and compatible fallback selection |
| Unsupported confidence claims | Scoped calibration, explicit unavailable states and separate verification evidence |
| Difficult-to-audit execution | Saved traces, stage telemetry, provider attempts and paired benchmark records |
| Unsafe policy replacement | Separate evaluation and explicit deployment gates before activation |

## Core features

- **Inference Studio:** conversational requests, follow-up context, supported attachments, execution DAGs, Markdown/mathematical responses and per-execution performance graphs.
- **Local computation:** arithmetic, financial calculations, unit conversion, statistics, symbolic operations, supported code-output analysis and schema-aware CSV analytics.
- **Knowledge Base:** document ingestion, section-aware indexing, hybrid retrieval, cited answers and document-derived calculations.
- **Model Registry:** configured roles, functional checks, actual operational providers, fallback reasons, quota observations and local-model state.
- **Execution Traces:** searchable execution history with route details, node outcomes, timing, verification and exports.
- **Benchmark Arena:** built-in and uploaded datasets, paired adaptive/fixed execution, resumable recorded progress and per-case comparisons.
- **Adaptive Learning:** observation collection, policy training, evaluation, gated activation and calibration readiness reporting.
- **Overview:** persistent historical benchmark comparisons, component health and recorded component usage.
- **Authentication:** email/password accounts, Google OAuth, persistent HttpOnly cookie sessions, session restoration, logout and account-owned workspace data.
- **Supported audio paths:** WAV/MP3 handling and optional local transcription, subject to installed dependencies, model availability and request limits.

Live execution and Sandbox fixtures remain separate. Sandbox output is explicitly simulated and does not establish actual provider performance.

## End-to-end inference workflow

1. **Authenticate and restore context.** Resolve the session, account-owned conversation and prior turns. A request can reference a conversation ID and a bounded message history.
2. **Prepare inputs.** Validate the request and register supported files. Documents become searchable sources; CSV/audio attachments receive IDs before execution.
3. **Analyze the task.** Deterministic parsers and the trained classifier identify intent, complexity, risk, required capabilities and missing information.
4. **Build candidate graphs.** Construct pathways such as local calculation, retrieval with extraction, retrieval plus arithmetic, or model generation with verification.
5. **Apply hard constraints.** Check capabilities, availability, disabled components, budgets and deadlines before comparing route utility.
6. **Execute the selected DAG.** Run eligible ready nodes, validate tool arguments and count provider attempts, including retries, against the budget.
7. **Assess the answer.** Keep exact verification, source support, independent model checking and statistical confidence distinct.
8. **Finish or recover.** Return the answer when its acceptance requirements pass. Otherwise change a relevant pathway, request clarification or stop honestly when no useful recovery remains.
9. **Persist and stream evidence.** Save the conversation and trace, publish execution events and make eligible observations available to the learning workflow.

For example, `Calculate 25 × 4` can use parsing, the calculator, independent numeric verification and response composition without a model call. A follow-up such as `Multiply that result by 3` can use the preceding conversation result.

## Technology stack

| Layer | Implementation |
|---|---|
| Frontend | React 19, TypeScript, Vite and TanStack Query |
| Graphs and visualization | React Flow (`@xyflow/react`), Recharts and backend-derived CSV chart data |
| Response rendering | React Markdown, GFM, syntax highlighting and KaTeX |
| Backend | Python, FastAPI, Pydantic, Uvicorn and asynchronous `httpx` clients |
| Persistence | SQLite with WAL, migrations, workspace ownership and persistent runtime configuration |
| Deterministic processing | Restricted Python AST evaluation, `Fraction`, standard-library statistics and SymPy |
| Documents and files | `pypdf`, `python-docx`, `openpyxl`, CSV processing and audio metadata handling |
| Retrieval | BM25, hashed-vector similarity, corpus-fitted TF-IDF/LSI and optional local Nomic embeddings |
| Machine learning | scikit-learn training/export, pure-Python intent inference and fitted routing/calibration artifacts |
| Model access | Gemini Developer API, Groq, OpenRouter and local Ollama |
| Optional speech runtime | `faster-whisper` and PyAV |
| Quality checks | pytest, Vitest, Testing Library, ESLint, TypeScript and Playwright |

Dependency manifests are [`backend/requirements.txt`](backend/requirements.txt), [`backend/requirements-train.txt`](backend/requirements-train.txt), [`backend/requirements-local.txt`](backend/requirements-local.txt) and [`frontend/package.json`](frontend/package.json).

## Intelligent routing and provider failover

### Roles, profiles and feasibility

Light, medium, advanced and verifier are **logical roles**, not four custom-trained foundation models. Each role resolves to an eligible concrete model. Selection considers functional checks, capability, observed health, estimated latency/cost and the selected execution profile.

Profiles include `auto`, `economy`, `speed`, `accuracy` and normalized custom weights. Hard constraints take precedence over utility scores. A trained policy influences supported route choices only when its mode, provider profile and validation state are compatible; otherwise deterministic rules and heuristic selection remain available.

| Provider mode | Eligible execution resources |
|---|---|
| `HYBRID_FREE` | Configured eligible cloud providers and local components |
| `LOCAL_ONLY` | Local tools and installed local models |
| `GEMINI_ONLY` | Gemini for model execution, with deterministic tools still available |

### Operational safeguards

- Track health, rolling request counts, cooldowns and circuit state by actual model ID, including when roles share a model.
- Decompose rate-limit, daily quota, network, authentication, timeout and temporary provider errors.
- Bound retries and escalation by the request deadline and attempt budget.
- Prefer a verifier different from the answer-generating model. A same-model check is less independent and is identified accordingly.
- Validate OpenRouter `:free` candidates against zero-price catalog entries. Gemini and Groq free-account confirmations are bound to credential fingerprints.
- Preserve automatic health-probe limits. A catalog entry or successful connection does not prove role competence or remaining quota.

**Dated operational evidence, not an availability guarantee:** on 8 December 2026, actual requests passed reference checks for `groq:openai/gpt-oss-120b` as advanced, `groq:openai/gpt-oss-20b` as verifier and `openrouter:nvidia/nemotron-3-ultra-550b-a55b:free` as an advanced fallback. The configured OpenRouter verifier returned HTTP 429. Gemini model listing authenticated successfully, but its bounded generation request timed out following previously recorded daily-quota failures. See the [provider repair evidence](docs/results/provider_availability_repair/summary.json).

## Deterministic tool execution

| Component | Supported work | Verification approach |
|---|---|---|
| Calculator | Arithmetic, scientific functions, percentages, interest, EMI, discounts, statistics and supported algebra/symbolic operations | Operation-specific independent recomputation, exact rational checks or substitution |
| Unit converter | Length, mass, time, area, volume, speed, data, energy, pressure, power and temperature | Dimensional checks, exact factors where applicable and round-trip checks |
| CSV analytics | Schema inspection, aggregates, filters, grouped comparisons, top/bottom rankings, date aggregation, missing values, unique counts and safe calculated measures | Re-resolve the requested operation, recompute using a separate row pass and audit chart values |
| Document arithmetic | Extract supported quantities from retrieved evidence and compute with local tools | Numeric verification plus source/evidence checks |
| Metadata | Supported document/file properties, PDF page counts, CSV shape and audio duration | Parse the actual registered file |

CSV results can produce bar, ranked horizontal bar, line and pie charts from computed data. Missing columns or unresolved intent produce clarification rather than an unrelated aggregate.

Mathematical expressions and CSV arithmetic use restricted parsers. The application does not provide unrestricted `eval`, arbitrary shell execution or general execution of model-generated programs. Currency display conversion uses retrieved exchange-rate data and preserves its provenance; it is separate from dimensional unit conversion.

## Confidence estimation and response verification

The **confidence threshold** is a configurable acceptance requirement. It is not the confidence estimate and must not directly determine its value.

CognixRoute distinguishes:

| Evidence | Meaning |
|---|---|
| Exact deterministic verification | A supported local operation passed its independent checks; this is not a statistical probability |
| Source/evidence verification | The response satisfies implemented citation and evidence checks |
| Independent model verification | Another eligible model checked the answer and returned supported/no-contradiction evidence |
| Calibrated answer confidence | A compatible validated artifact mapped actual execution features to an estimated correctness probability |
| Unavailable confidence | No eligible artifact or execution evidence supports a numerical estimate |

The runtime checks calibration status, deployment gates, provider profile, intent domain, feature schema, finite coefficients and trained feature bounds. It returns unavailable confidence rather than extrapolating outside those bounds. Verification flags alone do not create verification evidence.

The packaged hybrid answer calibrator uses logistic features and an isotonic mapping. Its fitted map contains a 0.95 plateau, and the existing trainer uses that upper bound. Shared estimates therefore need not indicate a threshold leak. The latest candidate tested a wider map but was not promoted because its calibration results regressed. See [`answer_calibration.py`](backend/app/answer_calibration.py) and the [calibration evaluation](docs/results/targeted_training_20261208/calibration_report.json).

## Knowledge base and RAG

1. Extract supported text and metadata from PDF, TXT/Markdown, DOCX and supported structured-file inputs.
2. Deduplicate and split content into section-aware chunks with document/page/section identifiers.
3. Retrieve only from the authorized selected-document scope.
4. Combine lexical BM25 and local similarity signals. Use local Nomic embeddings when available, with corpus-fitted TF-IDF/LSI and bounded lexical fallbacks.
5. Return an extractive answer or provide relevant evidence to an eligible model.
6. Check source references and supported quantities. For document calculations, verify both the arithmetic and evidence.

SQLite stores the documents and chunks; the application does **not** require a separate managed vector-database service. Retrieval and embedding caches are content/scoped so cache reuse does not expand access to other documents. Missing evidence can produce an absence disclosure instead of an invented fact.

## Adaptive learning and training methodology

Learning reuses saved execution observations and reviewed datasets. It does not train a new foundation language model during ordinary inference.

- **Intent classification:** exported word/character TF-IDF features, an SVM classifier, grouped validation and temperature scaling. Runtime inference loads JSON coefficients without a pickled model.
- **Complexity estimation:** structural/request features with an optional learned coarse estimate. The learned category applies only when the artifact is active and its prediction passes the confidence guard; high-risk and structural safeguards remain.
- **Routing policy:** a smoothed route table and logistic predictor trained from graded route observations. Collection validation checks split integrity, mode and provider compatibility.
- **Performance estimates:** existing fitted latency, token and route-success estimators. Their predictions are estimates, not measured execution telemetry or billing.
- **Answer calibration:** compatible nine-feature execution observations, separate fitting/validation/evaluation and explicit deployment checks.
- **Experimental candidates:** isolated artifacts and reviewed prompt/context resources remain separate from production until eligibility requirements pass.

The learning workflow is **Collect Observations → Train Routing Policy → Evaluate Policy → Activate Validated Policy → Calibrate Confidence**. Activation requires validation and held-out policy evaluation and rejects attempts to bypass the gates. Policies and operation status persist across restarts. Insufficient data retains the existing route behavior.

The repository also contains an offline supervised dataset/Colab workflow and [`CognixRoute_API_Performance_Training.ipynb`](scripts/CognixRoute_API_Performance_Training.ipynb). Dataset membership does not imply that every label is reviewed or approved. Evaluation prompts must remain outside training, and previously consumed historical holdouts are not fresh independent deployment evidence.

## Real-time performance monitoring

- **Inference Studio:** SSE execution events update the active DAG and a per-execution cumulative elapsed-time graph. Hover information uses recorded stage durations. Graphs remain associated with their execution history.
- **Adaptive Learning:** SSE snapshots update operation state and measured results, with automatic polling fallback, reconnect/disconnected states and provider/mode separation. Progress percentages appear only where backend progress is measurable.
- **Overview:** historical performance compares matching recorded adaptive/fixed benchmark requests in the authenticated workspace. Tooltips and summary metrics use those same matched records.
- **Benchmark Arena:** latency comparisons update as selected-run cases finish, retaining failed/timed-out outcomes and status information.

Monitoring reads existing execution data. Rendering a chart or polling learning status does not generate model answers. Inference Studio telemetry and benchmark comparisons remain distinct.

## Adaptive versus fixed benchmarking

The paired runner submits matching questions and evidence to both arms, records per-case outputs and applies the same configured grading criteria. It retains cancellation/resume progress and reports dataset version, baseline, provider mode and budgets.

| Adaptive arm | Fixed arm |
|---|---|
| Selects a feasible computational graph | Uses a configured baseline role/pipeline |
| Can use deterministic mathematical tools | Uses model generation, with the baseline's allowed evidence preparation |
| Can replan within budgets | Does not use adaptive escalation |
| Selects verification according to task/policy | Optional fixed verification depends on the chosen baseline |

Grading includes numeric tolerances and units, accepted text forms, explicit absence/clarification criteria and rubric keyword groups. Open-ended/code rubric success is a proxy, not executed-program correctness or expert certification.

Important interpretation rules:

- Keep Live results separate from Sandbox fixtures.
- Disclose excluded unsupported cases and preserve their historical rows. Supported audio cases remain eligible.
- Report accuracy denominators, failures and timeout definitions explicitly.
- Treat unpriced or missing-usage cost fields as unavailable, never zero expenditure.
- Distinguish whole-cohort latency from the benchmark summary's **matched-success** latency calculation.
- Record actual model IDs for both arms. A fixed **role** can resolve to different available providers between cases; this is not a strictly pinned single-model experiment.

### Performance metrics and validation results

#### Recorded 32-case paired execution

The following values are from the **cold phase, `HYBRID_FREE`, `fixed_light` baseline route** in [`final_benchmark_v5`](docs/results/final_benchmark_v5/hybrid_free/summary.json). They agree with the [64 per-arm observation records](docs/results/final_benchmark_v5/hybrid_free/cold_observations.jsonl) and the [frozen 32-case input suite](docs/results/final_benchmark_v5/hybrid_free/frozen_cases.json).

| Metric | Adaptive | Fixed baseline role |
|---|---:|---:|
| Graded task success | 32/32 (100.00%) | 23/32 (71.88%) |
| Mean end-to-end latency | 377.50 ms | 2,444.68 ms |
| Median end-to-end latency | 13.81 ms | 1,389.49 ms |
| P95 end-to-end latency | 1,943.21 ms | 6,864.66 ms |
| Recorded failure rate | 0/32 (0.00%) | 4/32 (12.50%) |
| Recorded timeout rate | 0/32 (0.00%) | 1/32 (3.12%) |
| Reported tokens | 4,425 | 15,363 |
| Provider attempts | 12 | 32 |
| Tool calls | 28 | 8 |
| Route-reference correctness | 31/32 (96.88%) | Not applicable |
| Total estimated API cost | Unavailable | Unavailable |

**Scope and limitations:** this is a small, engineering-authored suite weighted toward local computation and retrieval. Two cases reward correct clarification or unavailable-current-information disclosure. Grading includes static proxies. The runner's overlap check does not prove semantic independence from every historical dataset. The baseline resolved to multiple concrete models across cases, including Gemini, Groq, OpenRouter and Ollama, so these records do not isolate the causal effect of routing against one pinned model. Cold/warm labels describe this runner's cache/unload procedure, not a universal hardware condition.

The saved summary reports **73.53% lower matched-success mean latency over 23 jointly correct cases** and **62.50% fewer provider attempts across the full cohort**. These are different populations. They describe this capture, not a general service-level guarantee. The [warm-phase report](docs/results/final_benchmark_v5/hybrid_free/warm_report.json) records different latency and timeout behavior and should not be pooled with the cold phase.

#### Classifier, routing and calibration evaluations

| Evaluation | Existing production artifact | Evaluated candidate | Interpretation |
|---|---:|---:|---|
| Intent accuracy | 87.36% | 88.51% | 87 historical final cases |
| Intent macro precision | 89.71% | 90.57% | Same classifier cohort |
| Intent macro recall | 87.36% | 88.51% | Same classifier cohort |
| Intent macro F1 | 86.76% | 87.74% | Candidate remains inactive |
| Answer calibration ECE, 80 observations | 3.988% | 4.826% | Rounded stored report values; candidate regressed |
| Answer calibration Brier score | 0.06955 | 0.06481 | Better Brier alone did not justify promotion |
| Routing replay correctness | 11/11 policy choices | 11/11 heuristic choices | No measured policy accuracy advantage on this cohort |

Sources: [targeted training summary](docs/results/targeted_training_20261208/summary.json), [classifier report](docs/results/targeted_training_20261208/classification_report.json), [calibration report](docs/results/targeted_training_20261208/calibration_report.json) and [routing replay](docs/results/targeted_training_20261208/routing_report.json).

The selected classifier fit used **2,341 training examples**, with **261 validation**, **257 test** and **87 final** examples. Thirty-two candidates were compared on validation. Another 198 approved training examples were trialed, but validation selected the original-data pool. The final taxonomy is historical and is not a supported-modalities-only score. Previously consumed test/final cohorts remain regression evidence, not newly unseen deployment validation.

Calibration candidate fitting used **236 training / 176 validation / 80 test** observations. On the **60 completed/uncertain-answer subset**, production/candidate ECE was **5.000% / 6.397%**, different from the full 80-observation result. The active calibrator's maximum validated complexity remains **0.813**; the tested **0.907** case is outside its domain. No high-complexity coverage expansion or improved candidate activation is claimed.

The [8 December provider repair](docs/results/provider_availability_repair/summary.json) also records a completed Live reasoning execution in **11,188.192 ms**, using a Groq advanced answer and a distinct Groq verifier. Its **4 provider attempts and 6,286 reported tokens** describe one execution, not a benchmark average.

## Technical innovation and applications

The central engineering contribution is the composition of **computational graphs**, rather than model selection alone. A local answer, retrieved quantity, generated explanation and independent check can be different nodes with explicit dependencies and budgets.

Practical applications include:

- Financial and operational calculations with inspectable assumptions and independent checks.
- CSV reporting, rankings, regional comparisons and computed visualizations.
- Internal document Q&A and evidence-derived arithmetic.
- Developer-facing explanations and supported static code-output analysis.
- Instrumented experiments comparing resource use across execution strategies.
- Local computation when cloud credentials, quotas or network connectivity are unavailable.

These are supported task patterns, not a claim of autonomous business decision-making or unrestricted agent execution.

## Installation and configuration

### Prerequisites

- Python **3.11–3.13**. The setup script defaults to `python3.12` and accepts `NEUROROUTE_PYTHON`.
- Node.js **20+** and npm.
- Optional: Ollama and sufficient memory/storage for the selected local models.
- Provider credentials only for cloud execution. Deterministic tools require no model API key.

The supplied `.command` scripts target a local development workflow and are tested primarily on macOS. The historical `NEUROROUTE_*` environment prefix remains for compatibility.

### Start the application

From the repository root:

```bash
NEUROROUTE_PYTHON=python3.12 bash setup.command
bash start.command
```

Setup creates the virtual environment, installs dependencies, creates `.env` only if missing, seeds sample data and installs frontend packages. It does not replace an existing `.env`.

Open **http://127.0.0.1:5173**. The backend runs at **http://127.0.0.1:8000**. Keep the launch terminal open; `Ctrl+C` stops its owned child services. The launcher refuses occupied ports rather than killing unrelated processes. Startup logs are in `data/backend.log` and `data/frontend.log`.

Separate terminals are also supported:

```bash
# Terminal 1, repository root
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
# Terminal 2, repository root
cd frontend
npm run dev
```

### Configuration reference

Use [`.env.example`](.env.example) as the variable reference. The project `.env` overrides stale shell configuration; `NEUROROUTE_ENV_FILE` can select a different file.

| Area | Variables / behavior |
|---|---|
| Gemini | `GEMINI_API_KEY`, `GEMINI_<ROLE>_MODEL`, optional `GEMINI_<ROLE>_FALLBACK_MODEL` |
| Groq / OpenRouter | `GROQ_API_KEY`, `OPENROUTER_API_KEY`, provider-specific `<PROVIDER>_<ROLE>_MODEL` mappings |
| Free-only execution | `FREE_TIER_ONLY=true`, confirmed account flags/fingerprints and `GEMINI_FREE_MODELS` |
| Local models | `OLLAMA_URL`, `OLLAMA_<ROLE>_MODEL`, `OLLAMA_CONTEXT`, memory and thinking controls |
| Persistence | `NEUROROUTE_DATA` defaults to the project data directory; the template sets `./data` |
| HTTP / ports | `CORS_ORIGINS`, `NEUROROUTE_BACKEND_PORT`, `NEUROROUTE_FRONTEND_PORT` |
| Google OAuth | `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, optional `GOOGLE_OAUTH_REDIRECT_URI` |
| Session signing | Optional `AUTH_SESSION_SECRET`; otherwise existing code persists a generated signing secret |
| Trusted service access | Optional `NEUROROUTE_ACCESS_TOKEN`; browser users authenticate with account sessions |

**Do not assume template model IDs are available to a new account.** Use provider discovery and functional role tests in Model Registry. Keep free-only execution enabled and confirm account billing settings before setting free-plan confirmations. Fingerprints are the first 12 hexadecimal characters of the credential's SHA-256 hash and must match the current credential. Never commit credentials or paste them into documentation.

For Google OAuth, register the exact application callback URL with the provider, for example `http://127.0.0.1:5173/api/auth/google/callback`, and use the same hostname consistently. Email/password login works independently of Google configuration. Password recovery currently provides local-administrator/Google guidance rather than sending a fabricated reset email.

Sessions use HttpOnly, SameSite cookies with Secure enabled for HTTPS. Protected APIs enforce session/trusted-service authentication and workspace ownership. This is a local application, not a hardened public multi-tenant deployment: external hosting requires appropriate HTTPS, origin/session configuration and operational hardening.

### Optional local models and audio

Install Ollama separately, start its service if it is not already running, and pull only the models you intend to use:

```bash
ollama serve
```

```bash
# In another terminal; these are recorded local role mappings, not universal hardware recommendations.
ollama pull gemma3:1b
ollama pull qwen3.5:4b
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

Set the corresponding `.env` role mappings and run functional checks. No validated local advanced-role model is claimed for the recorded memory-constrained setup. Optional CPU transcription uses:

```bash
.venv/bin/python -m pip install -r backend/requirements-local.txt
.venv/bin/python -m scripts.download_local_audio
```

The local scheduler, model-size limits, context budget and model residency controls help manage memory pressure. Actual feasibility depends on the installed models and available hardware.

### Data and credentials

Keep `.env`, `data/`, provider keys, session material and private uploads outside version control. Preserve `data/` and its backups when moving the application if account history must survive. Do not publish runtime logs, private database contents or unredacted traces as portfolio evidence.

## Repository structure

```text
CognixRoute/
├── backend/
│   ├── app/
│   │   ├── main.py                  # API, uploads, SSE and execution endpoints
│   │   ├── auth/                    # OAuth, accounts, sessions and ownership
│   │   ├── intent.py                # Hybrid request analysis
│   │   ├── routing.py               # Candidate DAGs, constraints and baselines
│   │   ├── execution.py             # Node execution, budgets and recovery
│   │   ├── providers.py             # Gemini, shared health and quota accounting
│   │   ├── cloud_providers.py       # Groq/OpenRouter catalog and execution adapters
│   │   ├── local_provider.py        # Ollama execution and local scheduling
│   │   ├── mathtools.py, units.py   # Deterministic calculation and conversion
│   │   ├── csv_analytics.py         # Schema-aware CSV planning and verification
│   │   ├── evidence.py, storage.py  # Evidence processing, retrieval and SQLite
│   │   ├── learning.py             # Observation, policy fit/evaluation/activation
│   │   ├── answer_calibration.py   # Scoped runtime answer calibration
│   │   └── artifacts/             # Production and isolated candidate artifacts
│   └── requirements*.txt
├── frontend/
│   ├── src/                        # Workspace, graphs, charts and authentication UI
│   ├── public/                     # Project assets
│   └── e2e/                        # Browser integration scenarios
├── datasets/                       # Intent, routing, evaluation and sample data
├── scripts/                        # Setup support, evaluation and offline training
├── docs/                           # Design notes, repair records and screenshots
│   └── results/                    # Versioned measured reports and observations
├── data/                           # Private runtime state; ignored by Git
├── tests/                          # Backend tests
├── .env.example                    # Credential-free configuration reference
├── setup.command
└── start.command
```

Some historical reports, artifact labels and compatibility variables retain the earlier project name. They should not be interpreted as the current feature inventory.

## Testing and validation

Run checks from the repository root:

```bash
.venv/bin/python -m pytest -q
```

```bash
cd frontend
npm test
npm run lint
npm run typecheck
npm run build
```

Browser integration requires the application to be running and a configured browser executable:

```bash
cd frontend
CHROME_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" npm run test:e2e
```

Use isolated test data for workflows that create accounts, uploads or executions. Some integration/collection scripts make real provider calls only after an explicit `--allow-live`; do not run expensive collections merely to check installation.

| Recorded validation | Evidence | Scope |
|---|---|---|
| Provider recovery regression | [Provider repair summary](docs/results/provider_availability_repair/summary.json) | 30 focused tests passed on 8 December 2026; separate actual provider requests are recorded in the same report |
| Training/candidate isolation | [Targeted training summary](docs/results/targeted_training_20261208/summary.json) | 31 focused tests passed; production artifact hashes remained unchanged |
| Browser/session integration | [Saved browser report](docs/results/tests/browser-playwright.json) | One recorded passing browser scenario; not a claim that every UI flow passed |
| Broader historical suites | [Backend XML](docs/results/tests/backend-pytest.xml), [frontend JSON](docs/results/tests/frontend-vitest.json) | Archived runs with their own timestamps and test counts, not current full-suite certification |

Coverage includes tool verification, confidence thresholds, artifact eligibility, provider errors, account isolation, benchmark data handling and frontend response mappings. A mocked provider test demonstrates code behavior, not real cloud availability. **No application regression suite, training or benchmark was rerun for this documentation-only revision.**

## Current limitations

- **Dataset scope:** small engineering-authored benchmarks and static grading rubrics cannot establish general-world answer accuracy. A fixed role is not necessarily one pinned model across a full run.
- **Classifier target:** the recorded production/candidate classifier evaluations remain below the desired 95% target. Historical taxonomies and consumed holdouts need careful interpretation.
- **Calibration coverage:** numerical confidence depends on provider/domain compatibility and feature bounds. Complex requests outside the validated range correctly show unavailable confidence. A fitted plateau limits resolution.
- **Policy evidence:** the recorded 11-case policy replay ties the heuristic; it does not demonstrate a learned-routing accuracy improvement. Unsupported groups retain fallback behavior.
- **Provider state:** free-tier quotas, rate limits and model catalogs change. Successful past checks do not guarantee future availability or remaining allowance.
- **Cost accounting:** prices are estimates, not invoices. Missing pricing or provider usage prevents a complete total; zero external API charge does not mean zero local compute cost.
- **Local resources:** larger models can exceed memory or deadline limits. Optional speech/embedding functionality requires separately installed dependencies and models.
- **Retrieval:** quality depends on extractable document text and available evidence. Missing or unsupported information cannot be verified by the knowledge base.
- **Programming:** generated code and keyword rubric matches do not establish correctness for arbitrary programs; general generated-code execution is not provided.
- **Deployment and recovery:** production hardening and outbound password-reset email are not complete. Archived screenshots and older narrative reports can lag current source behavior.

## Future enhancements

The following are proposed work, not implemented results:

- Expand independently reviewed observations for difficult reasoning and under-covered provider/domain combinations.
- Replace previously consumed deployment holdouts with genuinely independent evaluation cohorts and stricter paraphrase/group leakage checks.
- Pin concrete baseline model identities across comparative runs and improve reproducibility of cache, hardware and provider conditions.
- Improve classifier performance and calibration resolution only when new held-out evidence supports promotion.
- Extend policy evaluation beyond small replay cohorts and measure whether the learned policy outperforms the heuristic.
- Improve deployment hardening, account-recovery delivery and privacy-reviewed demonstration assets.

For deeper implementation context, start with the source modules linked above and the versioned evidence under [`docs/results/`](docs/results/). Older narrative documentation is historical context where it conflicts with current code or newer measured reports.
