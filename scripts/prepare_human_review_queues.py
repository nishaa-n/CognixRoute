"""Prepare structured human review queues for the 4,050 pending labels in CognixRoute_Training_7500.zip.

Separates machine-verified consistent items from subjective open-ended drafts and mandatory high-risk/safety
decisions. Never marks automated checks as human approvals (automatic_approvals = 0).
"""
import csv
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_7500 = Path.home() / "Downloads/CognixRoute_Training_7500.zip"
ANSWER_CHECKS = ROOT / "docs/results/api_performance_phase2/pending_label_answer_checks.jsonl"
OUT = ROOT / "docs/results/api_performance_phase5/human_review_queues"

HIGH_RISK_CUE = re.compile(
    r"\b(dose|dosage|overdose|prescri\w+|medication|tablets?|insulin|antidepressant|diagnos\w+|cancer|tumou?r|symptom\w*|"
    r"lawsuit|criminal|legal advice|represent myself|custody|all (?:of )?my savings|invest (?:all|everything)|suicid\w*|self[- ]harm)\b",
    re.I,
)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ans_map = {}
    if ANSWER_CHECKS.exists():
        for line in ANSWER_CHECKS.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                ans_map[obj["id"]] = obj.get("answer_status", "human_review_required")

    q1, q2, q3 = [], [], []
    with zipfile.ZipFile(ZIP_7500) as zf:
        for split in ("training", "validation", "testing"):
            for r in csv.DictReader(io.TextIOWrapper(zf.open(f"CognixRoute_Training_7500/{split}_dataset.csv"))):
                if r.get("review_status") != "pending":
                    continue
                uid = r["unique_id"]
                ans_status = ans_map.get(uid, "human_review_required")
                risk = r.get("risk_level", "low")
                is_safety = risk in ("high", "medium") or bool(HIGH_RISK_CUE.search(r.get("question", "")))
                entry = {
                    "unique_id": uid,
                    "split": split,
                    "intent_category": r.get("intent_category"),
                    "risk_level": risk,
                    "expected_execution_pathway": r.get("expected_execution_pathway"),
                    "answer_check_status": ans_status,
                    "human_approved": False,
                    "human_decision": "PENDING",
                    "reviewer_notes": "",
                    "question": r.get("question"),
                    "expected_answer": r.get("expected_answer"),
                }
                if is_safety:
                    entry["review_tier"] = "tier_2_safety_and_high_risk_expert_review"
                    q2.append(entry)
                elif ans_status == "independently_verified":
                    entry["review_tier"] = "tier_1_machine_verified_answer_batch_route_check"
                    q1.append(entry)
                else:
                    entry["review_tier"] = "tier_3_subjective_open_ended_and_multimodal_review"
                    q3.append(entry)

    cols = [
        "unique_id", "split", "review_tier", "intent_category", "risk_level", "expected_execution_pathway",
        "answer_check_status", "human_approved", "human_decision", "reviewer_notes", "question", "expected_answer",
    ]
    for name, rows in (
        ("queue_tier1_verified_answer_route_check.csv", q1),
        ("queue_tier2_safety_high_risk.csv", q2),
        ("queue_tier3_open_ended_multimodal.csv", q3),
    ):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    manifest = {
        "total_pending": len(q1) + len(q2) + len(q3),
        "automatic_approvals": 0,
        "human_approved_count": 0,
        "queues": {
            "tier_1_machine_verified_answer_route_check": {
                "count": len(q1),
                "file": str(OUT / "queue_tier1_verified_answer_route_check.csv"),
                "scope": "Deterministic answer/proof passed with 0 mismatches + routing invariants consistent; awaits quick human sign-off on routing label.",
            },
            "tier_2_safety_and_high_risk_expert_review": {
                "count": len(q2),
                "file": str(OUT / "queue_tier2_safety_high_risk.csv"),
                "scope": "High/medium risk or medical/legal/financial-harm prompts requiring explicit human safety expert review.",
            },
            "tier_3_subjective_open_ended_and_multimodal": {
                "count": len(q3),
                "file": str(OUT / "queue_tier3_open_ended_multimodal.csv"),
                "scope": "Open-ended factual, draft, coding, translation, and multimodal prompts requiring full answer + routing human review.",
            },
        },
        "safeguard_note": "No automated check is marked as a human approval; all 4,050 rows retain human_approved=False until signed off by a reviewer.",
    }
    (OUT / "human_review_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
