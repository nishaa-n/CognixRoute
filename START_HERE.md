# Start here — CognixRoute v0.3

## 1. Install into your existing project folder
Unzip over a **copy** of your current folder, or into a fresh folder and copy your working `.env` into it. Your `.env` (with the new key) is not in this ZIP and is never overwritten. Your `data/neuroroute.db` is migrated in place on first start after an automatic backup to `data/backups/`.

```bash
cd "$HOME/Downloads/NeuroRoute-v2"
bash setup.command      # installs pinned deps, indexes sample policy, npm ci
bash start.command      # open http://127.0.0.1:5173
```

## 2. Check the configuration (uses at most 4 requests)
1. Model Registry → the bar shows "API key configured (fingerprint …)". If you edited `.env` while running, click **Reload .env** (resets cached health so the old key's state is not reused).
2. Optionally open http://127.0.0.1:8000/api/providers/models to list the model IDs your key can use (no generation quota consumed).
3. Test connection once per model card only if needed. Results are cached for 60 s; repeated clicks do not spend quota.
4. Add your dashboard limits to `.env` as `GEMINI_RATE_LIMITS_JSON` (see `.env.example`) so CognixRoute stops before hitting 429s. Strongly recommended: set `GEMINI_VERIFIER_MODEL` or `GEMINI_VERIFIER_FALLBACK_MODEL` to a model other than `gemini-3.6-flash`.

## 3. Try without spending quota
Studio → Compound interest / Safe calculation / Unit conversion / Multi-tool examples; Knowledge Base → upload `datasets/samples/sample_company_policy.txt` → Document + calculator and Missing evidence examples. All run with zero model calls. Full checklist: `docs/MANUAL_TEST_GUIDE.md`.

## 4. Measure (consumes quota)
```bash
source .venv/bin/activate
python -m scripts.benchmark --mode live --dataset smoke_v3 --baseline fixed_medium --allow-live
python -m scripts.benchmark --mode live --dataset heldout_v3 --baseline fixed_medium --allow-live
```
Results → `docs/results/`. Update `docs/BENCHMARK_RESULTS.md` with what you measured.

## 5. Fit the live routing policy (consumes quota)
```bash
python -m scripts.routing_workflow collect --mode live --allow-live   # add --limit 12 on tight quotas
python -m scripts.routing_workflow fit --mode live
python -m scripts.routing_workflow evaluate --mode live
python -m scripts.routing_workflow activate --mode live               # refused if not better than heuristic
python -m scripts.routing_workflow calibrate --mode live              # needs ≥50 graded samples
```
Or use the Adaptive Learning page buttons.

## 6. Audio sample
`bash scripts/make_sample_audio.sh` (macOS `say`) creates `datasets/samples/sample_meeting_audio.wav`.

## 7. Checks
```bash
python -m pytest -q
cd frontend && npm test && npm run lint && npm run typecheck && npm run build
```

## CognixRoute ZIP

The archive extracts into `CognixRoute/`. For a fresh extraction, copy your existing private `.env` and `data/` from the working installation before starting if you want the same credentials, uploaded datasets and history. They are deliberately excluded from the shareable archive. Do not replace a working `.env` with the example. Existing internal environment names and `neuroroute.db` remain compatible.

```bash
cd "$HOME/Downloads/CognixRoute"
bash setup.command
bash start.command
```

Ollama weights and optional Whisper dependencies are installed separately with `bash setup-local.command`; existing system-installed weights can be reused. Current installed source changes already run in the existing project directory.


Multi-provider extension: see docs/MULTIPROVIDER_RESULTS.md for validated models, strict free-plan configuration, measured six-case results and remaining limitations. Existing credentials and private data are excluded from the ZIP; preserve your working .env and data directory when moving the project.
