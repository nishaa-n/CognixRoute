# macOS hybrid setup and reproducible validation

Use the existing project; private `.env` credentials stay on the Mac.

```bash
cd "/Users/nisha/Downloads/NeuroRoute"
bash setup.command
bash setup-local.command
bash start.command
```

The tested machine is Apple M2 with 8 GB unified memory. Ollama 0.40.17 was already installed. Local model inference is sequential with a default 4096-token context, bounded output and execution deadlines. CPU-only Ollama can be explicitly selected with `OLLAMA_CPU_ONLY=1`; Whisper uses CPU int8 with two threads. No Windows/CUDA configuration is needed.

Select **Hybrid**, **Local only**, or **Gemini only** in the top bar. Hybrid is the default. Provider preference persists in SQLite and the UI. Local-only generation is guarded in the backend and background health monitoring; it never falls back to cloud inference. Currency service requests are separate from inference and use the existing cache.

Validated local roles: Gemma 3 1B (light), Qwen 3.5 4B (medium), Gemma 3 4B (verifier), Qwen 2.5 VL 3B (vision), Nomic Embed Text (retrieval), and Whisper tiny.en (speech). These are bounded functional validations, not broad accuracy guarantees. No local Advanced candidate passed the runtime/functional checks. The installed 6.6 GB Gemma 4 and a proposed 9B download were not used under the tested memory limit. Failed candidates and their actual results remain in the report.

Model weights are deliberately excluded from the submission archive. Run the local setup script on the deployment Mac. Model tags can change upstream, so startup discovers capabilities and actual functional checks govern availability. See `local_models.json` for mappings, limitations and licensing links; Gemma terms apply to its downloaded weights. The public JFK audio fixture comes from the official OpenAI Whisper test repository.

## Training and evaluation

Install the optional training dependencies before running regression/training scripts:

```bash
.venv/bin/python -m pip install -r backend/requirements-train.txt
.venv/bin/python -m pytest -q
cd frontend
npm test
npm run lint
npm run build
```

The active intent classifier is preserved because the newly trained candidate failed the validation gate. The complexity candidate is likewise inactive. Exact candidate metrics and failure lists are retained. Historical classifier final data is consumed audit data and is never described as newly unseen.

The local numerical collection uses separate task-family partitions. All original observations, including failed or incorrect outputs, remain retained. The first parameter-level split was corrected; its earlier results are superseded. A new square-root/median/compound-interest final set was frozen before execution. Only training rows enter operational observations; final/validation data never enters feedback learning.

Run long workflows in a dedicated environment/data directory if you want to preserve the current runtime database unchanged. `NEUROROUTE_ENV_FILE` selects a project-relative configuration file; specify `NEUROROUTE_DATA` there for isolation. Do not copy private API credentials into reports.

```bash
.venv/bin/python -m scripts.train_hybrid_intent
.venv/bin/python -m scripts.train_hybrid_complexity
.venv/bin/python -m scripts.collect_hybrid
.venv/bin/python -m scripts.validate_hybrid_holdout
.venv/bin/python -m scripts.fit_hybrid
.venv/bin/python -m scripts.train_performance /absolute/path/to/data/router-training/live/collection_v3.json
.venv/bin/python -m scripts.validate_local_suite
.venv/bin/python -m scripts.evaluate_retrieval_repair
```

The collection and frozen holdout scripts checkpoint actual results. They resume completed case/arm pairs instead of repeating requests. Do not rewrite the frozen holdout after examining results. Fresh evaluation beyond the supplied consumed audits requires new, independently labelled cases.

The existing workflow also supports local-only provider selection:

```bash
.venv/bin/python -m scripts.routing_workflow collect --mode live --provider-mode LOCAL_ONLY
.venv/bin/python -m scripts.routing_workflow fit --mode live
.venv/bin/python -m scripts.routing_workflow evaluate --mode live
.venv/bin/python -m scripts.routing_workflow activate --mode live
```

Cloud collection still requires its explicit `--allow-live` flag. Local models consume compute/memory even though their external API expenditure is zero. The trained policy and calibrator are limited to their validated provider/task scope. They do not establish 95% accuracy on general, document, Gemini or multimodal answers.

The Benchmark Arena includes **Hybrid submission validation · 16 mixed cases** and a **fixed local Gemma** pipeline. Both arms receive identical questions, attachments, reference documents, scoring rules and comparable budgets. Accuracy for open-ended cases uses explicitly reported static rubrics, not model confidence. Reports retain failures and distinguish estimated list-price costs from unknown provider billing and known zero local external API expenditure.
