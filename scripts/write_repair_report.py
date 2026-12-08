import json,math,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/neuroroute-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('docs/results/repair')
def read(name):return json.loads((ROOT/name).read_text())
def main():
 r=read('training_v2.json');b=read('live_paired_benchmark.json')['summary'];num=read('deterministic_suite.json');retrieval=read('retrieval_evaluation.json');perf=read('performance_training.json');complexity=read('complexity_training.json')
 labels=r['confusion_matrix']['labels'];matrix=r['confusion_matrix']['matrix'];fig,ax=plt.subplots(figsize=(15,13));im=ax.imshow(matrix,cmap='Blues');ax.set_xticks(range(len(labels)),labels,rotation=90,fontsize=7);ax.set_yticks(range(len(labels)),labels,fontsize=7);ax.set_xlabel('Predicted intent');ax.set_ylabel('Reference intent');ax.set_title('Final request-classifier confusion matrix — 87 cases, all errors retained')
 for i,row in enumerate(matrix):
  for j,v in enumerate(row):
   if v:ax.text(j,i,str(v),ha='center',va='center',fontsize=6,color='white' if v>=2 else 'black')
 fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(ROOT/'confusion_matrix_final.png',dpi=180);plt.close(fig)
 final=r['final'];before=r['baseline']['final'];legacy=r['test'];a,f=b['adaptive'],b['fixed']
 text=f'''# CognixRoute optimization report — 6 December 2026

The tested repair improves the installed project, but **does not meet all requested accuracy targets or every research-scale requirement**. All five attached specifications and the latest inline instructions were reviewed. The detailed requirement-by-requirement status is in [REQUIREMENTS_REPAIR_2026.md](REQUIREMENTS_REPAIR_2026.md). Later instructions to preserve the sidebar and simplify Benchmark Arena take precedence over older requests for additional visible controls or a new navigation entry.

## Measured results

| Measurement | Original installed checkpoint | Trained classifier |
|---|---:|---:|
| Legacy audit accuracy (257 unchanged cases) |78.21%|{legacy['accuracy']:.2%}|
| Final accuracy (87 separately authored requests) |{before['accuracy']:.2%}|{final['accuracy']:.2%}|
| Final macro precision |{before['macro_precision']:.2%}|{final['macro_precision']:.2%}|
| Final macro recall |{before['macro_recall']:.2%}|{final['macro_recall']:.2%}|
| Final macro F1 |{before['macro_f1']:.4f}|{final['macro_f1']:.4f}|
| Final correct / incorrect |{before['correct_predictions']} / {before['incorrect_predictions']}|{final['correct_predictions']} / {final['incorrect_predictions']}|

All four requested classifier targets above95% / F1above.95 remain unmet. The approximate95%Wilson interval for final accuracy is78.76–92.79%. There are only three final examples per class, so class-wise estimates are imprecise. These are curated/synthetic and author-written requests, not a representative real-user study. Independent model/tool selection accuracy above95% has **not** been established; it is not substituted with intent accuracy or answer confidence.

The user's supplied1,568training/248testing/20errors run was not found. The installed checkpoint reported1,386fitted/257testing/56errors. All56recorded errors were audited and retained in `baseline_error_analysis.json`; all final11errors, confusion matrices and class-wise results are in `training_v2.json`. No failed predictions were excluded and the old evaluation set was not changed.

## Actual training

- Request classifier:2,341training examples;261separate calibration examples;257unchanged legacy audit cases;87final cases;29intent classes. Word1–2gram and character3–4gram TF-IDF, six Logistic Regression/LinearSVC configurations, three-fold stratified grouped cross-validation. Vocabulary fitting occurs inside each fold. Balanced class-weight alternatives were evaluated; the best CV model was LinearSVC(C=1). Final performance did not select the model or hyperparameters.
- Temperature scaling used only the261calibration examples. All test predictions matched pure-Python JSON inference. Classifier training duration: {r['training_duration_seconds']:.2f}seconds on Apple arm64 CPU. Gemini/foundation model weights were not trained.
- Complexity:1,250coarse author-reviewed family examples /87test. Accuracy{complexity['test']['accuracy']:.2%}, macroF1{complexity['test']['macro avg']['f1-score']:.4f}; grouped CV macroF1.5627. The candidate was **not activated** because validation was inadequate. Structural complexity safeguards remain active.
- Genuine route telemetry:43training,22validation,31test observations. Ridge regression estimates latency and tokens; logistic regression estimates rubric-defined route success. Held-out latency MAE{perf['components']['latency_ms']['test_mae']:.2f}ms; tokens MAE{perf['components']['tokens']['test_mae']:.2f}; route-success Brier{perf['components']['route_success']['test_brier']:.4f}. These are small-sample predictions in advanced route metadata, never actual request timings or billed charges. A separately labelled provider-failure predictor is not trained.
- Checkpoints, datasets, scripts, reports and histories persist. The original checkpoint remains archived under `docs/results/repair/intent_model_before.json`. Feedback opinions alone are never trusted correctness labels; deterministic corrections require independent recomputation. Benchmark and final evaluation requests are quarantined from feedback training. Candidate routing policies still require validation before activation. A general longitudinal feedback improvement has not been proven.

## Genuine local execution

{num['passed']:,}/{num['executed']:,}numerical cases passed, including15,000arithmetic,10,000finance,10,000conversions,200statistics,120binomial and120small-matrix cases. Independent references use Fraction, Decimal and standard statistics. Every generated case was executed. The first conversion harness incorrectly expected embedded verification; it was corrected to call the actual unit-verification API, and the initial run is retained. This is not a100,000-case cross-domain AI benchmark.

New local tools support bounded polynomial differentiation/integration and rational square matrices up to4×4. Expressions use a whitelisted AST; no `eval`, `sympify`, generated shell/code execution or unrestricted symbolic parser is used. Existing financial, statistical, unit and binomial tools are preserved. The three-server probability is.028=2.8%, with zero model calls.

## Actual live paired benchmark

Eight identical cases, adaptive routing versus fixed Medium, with identical reference isolation and shared per-case limits:

| Metric | Adaptive | Fixed Medium |
|---|---:|---:|
| Correct / attempted |{a['correct']} / {a['attempted']}|{f['correct']} / {f['attempted']}|
| Mean response time |{a['mean_latency_ms']:.2f}ms|{f['mean_latency_ms']:.2f}ms|
| Median response time |{a['median_latency_ms']:.2f}ms|{f['median_latency_ms']:.2f}ms|
| Provider tokens |{a['tokens']}|{f['tokens']}|
| Model calls |{a['model_calls']}|{f['model_calls']}|
| Tool calls |{a['tool_calls']}|{f['tool_calls']}|
| Estimated API cost (USD) |${a['estimated_cost_usd']:.8f}|${f['estimated_cost_usd']:.8f}|

Estimated cost was85.33%lower, but adaptive mean latency was35.67%slower. Eight cases do not establish statistically meaningful or general superiority. Both costs derive from actual provider-reported token usage and stored list pricing; they are not provider billing statements. The initial inadequate-budget run is preserved. Numeric evaluation was repaired to recognize final answer sections and percentage/fraction equivalence, with incorrect-answer regression checks.

## Documents, multimodal processing and verification

Original document bytes and metadata are persisted for new uploads. PDF/TXT/Markdown/DOCX/XLSX/JSON ingestion, previews, original downloads, rename, reindex and deletion are functional. Legacy originals cannot be recovered from an index without re-uploading. A local optional RapidOCR worker actually extracted text from an image-only PDF containing a2400rupee travel allowance. OCR is bounded by size/page/image/time limits, runs without credentials and warns about recognition errors.

Retrieval combines stemmedBM25, a corpus-fitted latent semantic index, hashed cosine and query coverage. Actual18-question retrieval Recall@5: {retrieval['metrics']['recall_at_5']:.2%}; precision@5:{retrieval['metrics']['precision_at_5']:.2%}; MRR:{retrieval['metrics']['reciprocal_rank']:.4f}. The90%recall target is unmet. Synonym-only questions remain a weakness; this is not a pretrained sentence encoder or BEIR evaluation. Citation-label validity is not answer faithfulness.

Live chart extraction returned120/180/90/210, total600and highestProductD; arithmetic was independently checked, while visual extraction remains unverified. A public Whisper speech fixture was genuinely transcribed and queried. Audio arithmetic counted two occurrences of“country”and computed2×3=6in one model call plus local computation; the response is correctly labelled uncertain because the transcript is not independently verified. Audio budget estimates now use duration rather than raw encoded byte size. Empty WAV files are rejected before a provider call.

Live PDF QA and metadata worked without model calls. A generated cited summary received cross-model support checking. Mere valid citations or an absence statement no longer grant a verified badge. Document recovery adds verification before escalating synthesis tier. All displayed metrics come from backend data.

## Interface and persistence

Benchmark Arena has one dataset-source selector with demo/upload/library/Knowledge Base/manual modes. Manual creation exposes only dataset name, question, expected answer, add/remove/save. Omitted task metadata and suitable numeric/exact evaluation are inferred in the backend; independently supplied labels/rubrics remain intact. Inferred labels are marked as such and never count as independent routing ground truth. CSV/JSON template links appear only in the upload dialog. Existing measured comparison, exports and history remain.

Learning evaluation now has readable metrics, a comparison chart, class-wise tables, an expandable confusion matrix and every incorrect prediction. Technical JSON stays available in advanced details and exports.

The desktop shell remains within100dvh. Final Response appears directly below the execution graph. Response, route, benchmark, document and history panels scroll internally. The input has a complete four-sided border and focus clearance. Navigation resets the page scroll position. History is within existing Execution Traces, preserving the sidebar; it supports type/date/model/status/search/order filters, detail/copy/export/reuse/delete/confirmed-clear. Available document and attachment references can be reused.

## Validation and practical limits

- Backend:191passed; one upstream Starlette/httpx deprecation warning.
- Frontend:21passed; lint, type checking and production build passed. Existing large-chunk build warning remains.
- Browser production build:1280×720and1440×900had no document overflow;390×844allowed vertical scrolling without horizontal overflow. Expanded technical details stayed inside the desktop frame. A real eight-table metadata answer had241pxavailable content height and3645pxscroll height, with document height equal to viewport. Arithmetic156appeared below the graph. All ten uploaded fixture documents and fifty actual local execution records were exercised in an isolated database.
- Production credentials and user database must remain untouched during deployment; a database/code backup and credential hash checks are recorded separately. Restart is required to load backend changes.
- Existing architecture is a single authenticated local workspace. Multiaccount login, Google OAuth, account-level isolation and a production penetration audit have not been implemented. No public exposure was enabled.
- Advanced and Verifier share an exhausted daily Gemini quota. Light and Medium passed actual connection checks. No new key, billing change or quota bypass was made.
- No NVIDIA GPU was available; no claim of100%general factual/programming/multimodal correctness, all10researchpredictors trained, or100,000crossdomainexecution is made. Remaining items are explicitly recorded in traceability.

## Run and reproduce

```bash
cd "/Users/nisha/Downloads/NeuroRoute"
bash start.command
```

If an old instance is running, pressCtrl+Cin its Terminal first. Dependencies have been installed for this local project. For a fresh environment:

```bash
bash setup.command
.venv/bin/python -m pip install -r backend/requirements-train.txt -r backend/requirements-ocr.txt
.venv/bin/python -m pytest -q
cd frontend
npm test
npm run lint
npm run build
```

Training scripts: `scripts.build_repair_dataset`, `scripts.train_repair`, `scripts.train_complexity`, `scripts.train_performance`. Treat the existing final set as consumed: future optimization needs a newly quarantined independent final set. Do not repeatedly tune against these87questions or train on benchmark answers. Full raw case results, first failed runs and corrected reruns are retained in `docs/results/repair`.
'''
 # Improve spacing in numeric prose while keeping reproducible paths/identifiers intact.
 import re
 text=re.sub(r'(?<=[A-Za-z%])(?=\d)', ' ', text);text=re.sub(r'(?<=\d)(?=[A-Za-z])',' ',text)
 text=text.replace('F 1','F1').replace('macroF1','macro F1').replace('training_v 2.json','training_v2.json').replace('arm 64','arm64').replace('100 dvh','100dvh').replace('above.95','above 0.95').replace('95%Wilson','95% Wilson')
 text=re.sub(r'macro F1(?=[0-9.])','macro F1 ',text)
 Path('docs/OPTIMIZATION_REPORT.md').write_text(text)
if __name__=='__main__':main()
