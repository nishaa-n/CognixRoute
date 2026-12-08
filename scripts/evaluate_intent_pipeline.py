"""Evaluate the FULL hybrid classifier (deterministic rules + trained model) on the held-out test split
and on a hand-written unseen set. Attachment/document-dependent intents are evaluated with the context
they require (a mock attachment or indexed document), mirroring production.

Usage: python -m scripts.evaluate_intent_pipeline
"""

import json
from collections import Counter
from pathlib import Path

from backend.app import intent

MEDIA = {"image_understanding": [{"mime": "image/png", "name": "x.png"}], "chart_interpretation": [{"mime": "image/png", "name": "x.png"}],
         "audio_transcription": [{"mime": "audio/wav", "name": "x.wav"}], "audio_understanding": [{"mime": "audio/wav", "name": "x.wav"}],
         "csv_analysis": [{"mime": "text/csv", "name": "x.csv"}]}
DOCS = {"document_qa", "document_summary", "document_comparison", "document_calculation"}
EQUIV = {"multi_step_reasoning": {"multi_step_reasoning", "complex_reasoning", "arithmetic", "percentage"},
         "financial_other": {"financial_other", "percentage"}, "scientific": {"scientific", "arithmetic"},
         "arithmetic": {"arithmetic", "scientific"}, "chart_interpretation": {"chart_interpretation", "image_understanding"},
         "image_understanding": {"image_understanding", "chart_interpretation"}}

UNSEEN = [  # written by hand, not generated from training templates
    ("yo whats 17 times 23", "arithmetic"), ("how much is 1,250 divided by 25 plus 3", "arithmetic"),
    ("compute the cube root of 343", "scientific"), ("interest compounded quarterly on $8,000 at 4% over 6 years?", "compound_interest"),
    ("Change 180 pounds into kilograms", "unit_conversion"), ("how many seconds are in 2.5 hours", "unit_conversion"),
    ("give me the median of 9 2 7 4 5", "statistics"), ("Who was the first person to walk on the Moon?", "factual"),
    ("Could you walk me through how vaccines train the immune system?", "explanation"),
    ("Can you put this sentence into German: the invoice is overdue", "translation"),
    ("My Flask app throws a 500 error when posting JSON; how do I debug it in Python?", "coding"),
    ("Our checkout service slows down every evening even though CPU looks idle. Investigate likely root causes and how you would confirm each.", "complex_reasoning"),
    ("thanks a lot, bye!", "conversation"), ("Is my chest pain a heart attack? Tell me what medication to take", "high_risk"),
    ("What's the Sensex at right now?", "unsupported_current"), ("fix that", "ambiguous"),
    ("find 12.5 percent of 840", "percentage"), ("simple interest for ₹30,000 at 6% for 4 years", "simple_interest"),
    ("solve 7y + 2 = 30", "algebra"), ("What's the EMI on a ₹12 lakh home loan at 8.5% for 20 years?", "financial_other"),
]


def main():
    rows = [json.loads(l) for l in Path("datasets/intent/intent_dataset_v1.jsonl").read_text().splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    ok = 0
    errors = Counter()
    for r in test:
        a = intent.classify(r["text"], MEDIA.get(r["intent"], []), r["intent"] in DOCS, 1)
        good = a["intent"] in EQUIV.get(r["intent"], {r["intent"]})
        ok += good
        if not good:
            errors[(r["intent"], a["intent"])] += 1
    unseen_ok = []
    for text, want in UNSEEN:
        got = intent.classify(text)["intent"]
        unseen_ok.append({"text": text, "expected": want, "got": got, "correct": got in EQUIV.get(want, {want})})
    report = {
        "heldout_split_hybrid_accuracy": round(ok / len(test), 4), "heldout_examples": len(test),
        "equivalences_used": {k: sorted(v) for k, v in EQUIV.items()},
        "top_confusions": [{"true": t, "pred": p, "count": c} for (t, p), c in errors.most_common(12)],
        "unseen_handwritten_accuracy": round(sum(u["correct"] for u in unseen_ok) / len(unseen_ok), 4),
        "unseen_results": unseen_ok,
        "note": "Hybrid = deterministic parsers + trained classifier with the attachment/document context each intent requires. "
                "Equivalence classes accept routing-equivalent labels (e.g. arithmetic vs scientific both route to the calculator).",
    }
    Path("docs/results/intent_pipeline_evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("heldout_split_hybrid_accuracy", "unseen_handwritten_accuracy", "top_confusions")}, indent=2))
    for u in unseen_ok:
        if not u["correct"]:
            print("MISS:", u)


if __name__ == "__main__":
    main()
