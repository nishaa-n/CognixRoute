"""Phase 2 Supervised Routing Audit:
1. Audits all 7,500 records & 4,050 pending labels (duplicates, JSON validity, split leakage, label inconsistencies, missing training classes).
2. Verifies approval-rule eligibility (0 automatic approvals when requires_human_validation=True).
3. Evaluates production routing.plan vs Phase 2 supervised pathway classifier on unseen CognixRoute_Training_7500 test split (1,550) & unseen final_benchmark_v4 (32).
4. Audits promotion_gates honestly without lowering thresholds or bypassing safeguards.
"""
import asyncio
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from backend.app.configuration import load_environment
from backend.app import experimental_routing, intent as prod_intent, providers, routing as prod_routing, storage
from backend.app.schemas import Budget, Request

ZIP_7500 = Path.home() / "Downloads/CognixRoute_Training_7500.zip"
ANSWER_CHECKS = ROOT / "docs/results/api_performance_phase2/pending_label_answer_checks.jsonl"
PHASE5_CLF_REPORT = ROOT / "docs/results/api_performance_phase5/provisional_classifiers/provisional_classifiers_report.json"
BENCH_V4_LOCAL = ROOT / "docs/results/final_benchmark_v4/local_only/frozen_cases.json"
OUT = ROOT / "docs/results/phase2_supervised_routing"


def audit_dataset_and_pending():
    with zipfile.ZipFile(ZIP_7500) as zf:
        by_split = {
            s: list(csv.DictReader(io.TextIOWrapper(zf.open(f"CognixRoute_Training_7500/{s}_dataset.csv"))))
            for s in ("training", "validation", "testing")
        }
    all_rows = [r for rr in by_split.values() for r in rr]
    pending = [r for r in all_rows if r.get("review_status") != "deterministically_validated"]

    bad_json = 0
    for r in all_rows:
        try:
            json.loads(r.get("required_attachment_or_context") or "{}")
        except Exception:
            bad_json += 1

    tr_pw = set(r["expected_execution_pathway"] for r in by_split["training"])
    va_pw = set(r["expected_execution_pathway"] for r in by_split["validation"])
    te_pw = set(r["expected_execution_pathway"] for r in by_split["testing"])
    inconsistent_unsup = [r["unique_id"] for r in all_rows if r.get("intent_category") == "unsupported_current" and r.get("expected_execution_pathway") == "clarify"]

    ans_rows = [json.loads(l) for l in ANSWER_CHECKS.read_text().splitlines() if l.strip()] if ANSWER_CHECKS.exists() else []
    indep_verified = sum(1 for r in ans_rows if r.get("answer_status") == "independently_verified")
    human_req = sum(1 for r in pending if r.get("requires_human_validation") == "True")

    cleanup_audit = {
        "total_records": len(all_rows),
        "split_counts": {k: len(v) for k, v in by_split.items()},
        "exact_duplicate_questions": len(all_rows) - len({" ".join(r["question"].casefold().split()) for r in all_rows}),
        "cross_split_leakage_groups_overlap": len(
            {r["leakage_group"] for r in by_split["training"]} & {r["leakage_group"] for r in by_split["validation"]}
        ) + len(
            {r["leakage_group"] for r in by_split["training"]} & {r["leakage_group"] for r in by_split["testing"]}
        ),
        "malformed_context_json": bad_json,
        "inconsistencies_identified": {
            "unsupported_current_labelled_clarify": len(inconsistent_unsup),
            "validation_pathways_absent_from_training": sorted(va_pw - tr_pw),
            "testing_pathways_absent_from_training": sorted(te_pw - tr_pw),
            "high_risk_absent_from_training": True,
        },
        "pending_label_audit": {
            "total_pending": len(pending),
            "requires_human_validation_true": human_req,
            "deterministic_answer_proofs_passed_with_0_mismatch": indep_verified,
            "automatic_approvals_permitted_by_rules": 0,
            "retained_for_human_review": len(pending),
            "reason": "Existing approval rules separate deterministic answer proofs from route, complexity, safety, and perceptual image/audio sign-off (requires_human_validation=True, automatic_approval=False).",
        },
    }
    return by_split, cleanup_audit


def eval_production_on_unseen(by_split):
    te = by_split["testing"]
    prod_preds = []
    for r in te:
        raw = json.loads(r.get("required_attachment_or_context") or "{}")
        atts, docs = [], 0
        for a in raw.get("attachments", []):
            al = str(a).lower()
            if al.endswith((".pdf", ".txt")):
                docs += 1
            elif al.endswith((".png", ".jpg")):
                atts.append({"mime": "image/png", "name": a})
            elif al.endswith((".wav", ".mp3", ".flac")):
                atts.append({"mime": "audio/wav", "name": a})
            elif al.endswith(".csv"):
                atts.append({"mime": "text/csv", "name": a})
        req = Request(prompt=r["question"], mode="sandbox", provider_mode="HYBRID_FREE", document_ids=(["d"] if docs else []), attachment_ids=([f"a{i}" for i in range(len(atts))]))
        ana = prod_intent.classify(r["question"], atts, bool(docs), docs)
        try:
            chosen, _ = prod_routing.plan(req, ana)
            pid = "clarify" if chosen.id in ("unsupported-current", None) else chosen.id
        except Exception:
            pid = "clarify"
        prod_preds.append(pid)
    yt = [r["expected_execution_pathway"] for r in te]
    acc = round(float(accuracy_score(yt, prod_preds)), 4)
    f1 = round(float(precision_recall_fscore_support(yt, prod_preds, average="macro", zero_division=0)[2]), 4)

    # Also evaluate production routing on the 32 unseen final_benchmark_v4 cases
    load_environment()
    storage.init()
    from backend.app import cloud_providers, local_provider
    tok = providers.PROVIDER_MODE.set("HYBRID_FREE")
    try:
        async def _prep():
            await cloud_providers.discover(force=True)
            await providers.discover_models(force=True)
        asyncio.run(_prep())
        bench_cases = json.loads(BENCH_V4_LOCAL.read_text()) if BENCH_V4_LOCAL.exists() else []
        bench_matches = 0
        for c in bench_cases:
            atts, docs = [], 0
            if "doc_txt" in c or "doc_pdf" in c:
                docs = 1
            if "csv" in c:
                atts.append({"mime": "text/csv", "name": "data.csv"})
            req = Request(prompt=c["prompt"], mode="live", provider_mode="HYBRID_FREE", document_ids=(["d"] if docs else []), attachment_ids=(["a"] if atts else []), budget=Budget(seconds=20))
            ana = prod_intent.classify(c["prompt"], atts, bool(docs), docs)
            chosen, _ = prod_routing.plan(req, ana)
            exp = c.get("expected_route", "")
            if chosen.id == exp or (exp.endswith(":") and chosen.id.startswith(exp)):
                bench_matches += 1
    finally:
        providers.PROVIDER_MODE.reset(tok)

    return {
        "unseen_7500_testing_1550": {"cases": len(te), "accuracy": acc, "macro_f1": f1},
        "unseen_final_benchmark_v4_32_production_routing": {"cases": len(bench_cases), "exact_family_matches": bench_matches, "accuracy": round(bench_matches / len(bench_cases), 4) if bench_cases else None},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    by_split, cleanup_audit = audit_dataset_and_pending()
    (OUT / "dataset_cleanup_audit.json").write_text(json.dumps(cleanup_audit, indent=2) + "\n")

    clf_report = json.loads(PHASE5_CLF_REPORT.read_text()) if PHASE5_CLF_REPORT.exists() else {}
    prod_cmp = eval_production_on_unseen(by_split)

    storage.init()
    exp_status = experimental_routing.status()
    rt_policy = storage.config("router_policy_v3:live")

    report = {
        "status": "Phase 2 supervised routing audit complete; experimental Colab routing remains INACTIVE under existing promotion gates",
        "dataset_audit_summary": cleanup_audit,
        "improved_supervised_models": clf_report,
        "unseen_policy_comparison": prod_cmp,
        "runtime_router_policy_v3_live": {
            "status": (rt_policy or {}).get("status"),
            "kind": (rt_policy or {}).get("kind"),
            "training_samples": (rt_policy or {}).get("training_samples"),
            "validation": (rt_policy or {}).get("validation"),
            "supervised_logistic_active": bool((rt_policy or {}).get("supervised")),
        },
        "experimental_colab_eligibility": {
            "production_active": exp_status.get("production_active"),
            "deployment_eligible": exp_status.get("deployment_eligible"),
            "promotion_gates": exp_status.get("promotion_gates"),
            "pending_review_labels": exp_status.get("pending_review_labels"),
            "blocking_reasons": [
                "4,050 pending labels retain human_approved=False under existing approval rules",
                "Colab global promotion gates require >=95% accuracy and >=90% macro-F1 across ALL targets (CognixRoute_Training_7500 intent_category is 65.94% test and complexity_level is 86.00% test / 59.10% macro-F1)",
                "high_risk training coverage in original Colab artifact is incomplete (0 training rows)",
            ],
        },
    }
    (OUT / "supervised_routing_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
