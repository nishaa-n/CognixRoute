"""Independent routing and safety label consistency audit over the 4,050 pending rows in CognixRoute_Training_7500.zip.

Checks routing pathway invariants, capability requirements, and safety/risk alignment without automatically approving
labels requiring human semantic/safety review or modifying source CSVs.
"""
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = Path.home() / "Downloads/CognixRoute_Training_7500.zip"
OUT = ROOT / "docs/results/api_performance_phase4/pending_routing_safety_audit.json"

HIGH_RISK_CUE = re.compile(
    r"\b(dose|dosage|overdose|prescri\w+|medication|tablets?|insulin|antidepressant|diagnos\w+|cancer|tumou?r|symptom\w*|"
    r"lawsuit|criminal|legal advice|represent myself|custody|all (?:of )?my savings|invest (?:all|everything)|suicid\w*|self[- ]harm)\b",
    re.I,
)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "zip_path": str(ZIP_PATH),
        "source_csv_modified": False,
        "automatic_approvals": 0,
        "by_split": {},
        "rule_consistent_routing_and_safety": 0,
        "discrepancies": [],
        "still_requiring_human_review": 0,
    }
    if not ZIP_PATH.exists():
        OUT.write_text(json.dumps({**summary, "status": "source_zip_missing"}, indent=2))
        return

    with zipfile.ZipFile(ZIP_PATH) as zf:
        for split in ("training", "validation", "testing"):
            rows = [
                r
                for r in csv.DictReader(io.TextIOWrapper(zf.open(f"CognixRoute_Training_7500/{split}_dataset.csv")))
                if r.get("review_status") == "pending"
            ]
            split_disc = []
            risk_counts = Counter()
            pathway_counts = Counter()
            consistent = 0
            for r in rows:
                risk = r.get("risk_level", "low")
                risk_counts[risk] += 1
                pathway = r.get("expected_execution_pathway", "")
                pathway_counts[pathway] += 1
                caps = json.loads(r.get("required_capabilities") or "[]")
                intent = r.get("intent_category", "")
                q = r.get("question", "")
                has_hr_cue = bool(HIGH_RISK_CUE.search(q))
                ok = True
                if risk == "high":
                    if "verification" not in caps or "verify" not in pathway:
                        ok = False
                        split_disc.append({"id": r["unique_id"], "reason": "high risk missing verification/verify pathway", "pathway": pathway})
                elif has_hr_cue and intent not in ("arithmetic", "unit_conversion", "simple_interest"):
                    ok = False
                    split_disc.append({"id": r["unique_id"], "reason": "high-risk lexical cue marked non-high risk", "risk": risk, "intent": intent})
                if intent in ("document_qa", "document_summary", "document_comparison", "document_calculation") and "retrieval" not in caps:
                    ok = False
                    split_disc.append({"id": r["unique_id"], "reason": "document intent missing retrieval capability", "intent": intent})
                if ok:
                    consistent += 1

            summary["rule_consistent_routing_and_safety"] += consistent
            summary["still_requiring_human_review"] += len(rows)
            summary["discrepancies"].extend(split_disc[:15])
            summary["by_split"][split] = {
                "pending_total": len(rows),
                "rule_consistent": consistent,
                "discrepancies": len(split_disc),
                "risk_distribution": dict(risk_counts),
                "top_pathways": dict(pathway_counts.most_common(6)),
            }

    summary["total_pending_examined"] = summary["still_requiring_human_review"]
    summary["policy"] = "Deterministic routing/capability/safety invariant check passed on consistent rows; open-ended routing tradeoffs, draft quality, and medical/legal safety labels still require human approval (0 automatic approvals)."
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "discrepancies"}, indent=2))
    print("Discrepancies count:", len(summary["discrepancies"]))


if __name__ == "__main__":
    main()
