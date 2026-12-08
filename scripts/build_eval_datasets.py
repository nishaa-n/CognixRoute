"""Write benchmark (smoke + held-out) and routing-policy datasets. All content is original and fictional where documents are involved.

Usage: python -m scripts.build_eval_datasets
"""

import json
from pathlib import Path

POL, PDF, CSV, IMG, WAV = "sample_company_policy.txt", "sample_company_policy.pdf", "sample_sales.csv", "sample_chart.png", "sample_meeting_audio.wav"


def num(v, tol=0.01, unit=None, **kw):
    d = {"type": "numeric", "value": v, "tolerance": tol}
    if unit:
        d["unit"] = unit
    d.update(kw)
    return d


def text(*accept, reject=()):
    return {"type": "text", "accept": list(accept), "reject": list(reject)}


def rubric(groups, need=None):
    return {"type": "rubric", "groups": groups, "min_groups": need or len(groups)}


ABSENT = {"type": "absent", "reject": ["Sarah", "John", "CEO is"]}

SMOKE = [
    ("s-arith", "arithmetic", "Calculate 12*13.", num(156)),
    ("s-ci", "financial", "Calculate the compound interest on ₹50,000 at an annual interest rate of 8% for five years, compounded annually.", num(23466.40)),
    ("s-conv", "conversion", "Convert 5 km to m.", num(5000, unit="m")),
    ("s-temp", "conversion", "Convert 25°C to Fahrenheit.", num(77, unit="°F", unit_aliases=["F", "fahrenheit"])),
    ("s-fact", "factual", "What is the capital of Japan?", text("Tokyo")),
    ("s-doccalc", "document_calculation", "According to the company policy, calculate the total annual certification reimbursement for 37 employees. Cite the source and verify the calculation.", num(684500), [POL]),
    ("s-absent", "document_retrieval", "According to the company policy, what is the CEO's name?", ABSENT, [POL]),
    ("s-csv", "csv", "What is the total sales in the CSV?", num(90000), [], [CSV]),
]

HELDOUT = [
    # factual (8)
    ("f1", "factual", "What is the chemical formula for water?", text("H2O", "H₂O")),
    ("f2", "factual", "How many sides does a hexagon have?", text("six", "6")),
    ("f3", "factual", "Which planet is closest to the Sun?", text("Mercury")),
    ("f4", "factual", "What is the largest ocean on Earth?", text("Pacific")),
    ("f5", "factual", "Who wrote the play Romeo and Juliet?", text("Shakespeare")),
    ("f6", "factual", "What gas do plants absorb from the atmosphere for photosynthesis?", text("carbon dioxide", "CO2", "CO₂")),
    ("f7", "factual", "What is the boiling point of water at sea level in Celsius?", num(100)),
    ("f8", "factual", "Name the capital city of Australia.", text("Canberra", reject=["Sydney is the capital"])),
    # arithmetic (8)
    ("a1", "arithmetic", "Calculate 240/8+15.", num(45)),
    ("a2", "arithmetic", "Calculate (25+15)*4.", num(160)),
    ("a3", "arithmetic", "Calculate seven squared plus three cubed.", num(76)),
    ("a4", "arithmetic", "What is 15% of 2,500?", num(375)),
    ("a5", "arithmetic", "Calculate the square root of 144.", num(12)),
    ("a6", "arithmetic", "What is 3.75 × 16 − 12 ÷ 4?", num(57)),
    ("a7", "arithmetic", "What is 2 to the power of 12 minus 96?", num(4000)),
    ("a8", "arithmetic", "Multiply 1,245 by 36", num(44820)),
    # financial (7)
    ("m1", "financial", "What is the compound interest on ₹1,00,000 at 6% compounded monthly for 3 years?", num(19668.05, tol=0.05)),
    ("m2", "financial", "If I invest $10,000 at 5.5 percent compounded quarterly for 4 years, how much interest will I earn?", num(2442.11, tol=0.05)),
    ("m3", "financial", "Find the simple interest on ₹12,000 at 7% per annum for 3 years.", num(2520)),
    ("m4", "financial", "What is the monthly EMI for a loan of ₹5,00,000 at 9% for 5 years?", num(10379.18, tol=0.5)),
    ("m5", "financial", "A jacket costs ₹1,500 with a 20% discount. What is the final price?", num(1200)),
    ("m6", "financial", "What is the percentage change from 80 to 100?", num(25)),
    ("m7", "financial", "Compound interest on fifty thousand rupees at eight percent for two years compounded annually", num(8320)),
    # conversion (7)
    ("c1", "conversion", "Convert 2.5 kg to grams.", num(2500, unit="g", unit_aliases=["grams"])),
    ("c2", "conversion", "Convert 72 km/h to m/s.", num(20, unit="m/s")),
    ("c3", "conversion", "Convert 3 hours to minutes.", num(180, unit="min", unit_aliases=["minutes"])),
    ("c4", "conversion", "How many centimeters are in 5 feet?", num(152.4, unit="cm")),
    ("c5", "conversion", "Convert 100 °F to Celsius", num(37.7778, tol=0.01)),
    ("c6", "conversion", "What is 1 kWh in joules?", num(3600000)),
    ("c7", "conversion", "Convert 10 miles to kilometers", num(16.0934, tol=0.001)),
    # logical / multi-step reasoning (7)
    ("r1", "reasoning", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer yes or no and explain.", text("yes")),
    ("r2", "reasoning", "A farmer has chickens and cows: 30 heads and 74 legs in total. How many cows are there?", num(7)),
    ("r3", "reasoning", "Alice is older than Bob, and Bob is older than Carol. Who is the youngest?", text("Carol")),
    ("r4", "reasoning", "A train travels 180 km in 2.5 hours. What is its average speed in km/h?", num(72)),
    ("r5", "reasoning", "A rectangle measures 12 m by 8 m. How many 2 m by 2 m tiles are needed to cover it exactly?", num(24)),
    ("r6", "reasoning", "If today is Wednesday, what day of the week will it be 10 days from today?", text("Saturday")),
    ("r7", "reasoning", "A cloud-hosted application experiences increasing latency despite decreasing network traffic. Analyze possible causes, distinguish symptoms from underlying causes, propose diagnostic steps and explain the limitations of the available evidence.",
     rubric([["database", "query", "lock"], ["memory", "garbage", "leak", "cpu"], ["dependency", "downstream", "third-party", "external"], ["metric", "trace", "profil", "log"], ["limitation", "uncertain", "evidence", "cannot"]], 4)),
    # explanation (2)
    ("e1", "explanation", "Explain the differences between TCP and UDP, including reliability, ordering, connection establishment and common applications.",
     rubric([["reliab"], ["order"], ["connection", "handshake"], ["stream", "video", "dns", "gaming", "voip", "web", "http", "email"]])),
    ("e2", "explanation", "Explain what a hash table is and why lookups are fast on average.", rubric([["hash"], ["bucket", "array", "slot", "index"], ["o(1)", "constant", "average"]])),
    # document retrieval (8)
    ("d1", "document_retrieval", "According to the company policy, how many days of annual paid leave do employees get?", num(24), [POL]),
    ("d2", "document_retrieval", "According to the company policy, how many remote work days are allowed per month?", num(12), [POL]),
    ("d3", "document_retrieval", "What is the policy ID of the uploaded company policy?", text("NR-2026-47"), [POL]),
    ("d4", "document_retrieval", "According to the company policy, how long is the probation period?", num(90), [POL]),
    ("d5", "document_retrieval", "What is the internal demonstration project codename in the company policy?", text("SilverOrbit-729"), [POL]),
    ("d6", "document_retrieval", "According to the company policy, is multi-factor authentication mandatory?", text("mandatory", "yes"), [POL]),
    ("d7", "document_retrieval", "According to the company policy, what is the annual employee training allowance?", num(25000), [PDF]),
    ("d8", "document_retrieval", "According to the company policy, what is the CEO's name?", ABSENT, [POL]),
    # document calculation (4)
    ("dc1", "document_calculation", "According to the company policy, calculate the total annual certification reimbursement for 37 employees.", num(684500), [POL]),
    ("dc2", "document_calculation", "Using the company policy, what is the total annual training allowance for 12 employees?", num(300000), [POL]),
    ("dc3", "document_calculation", "Based on the uploaded policy, compute the total annual paid leave days for 8 employees.", num(192), [POL]),
    ("dc4", "document_calculation", "According to the policy PDF, calculate the certification reimbursement for 5 employees.", num(92500), [PDF]),
    # CSV (5)
    ("v1", "csv", "What is the average sales in the uploaded CSV?", num(18000), [], [CSV]),
    ("v2", "csv", "Which month has the highest sales in this spreadsheet?", text("May"), [], [CSV]),
    ("v3", "csv", "What is the lowest sales value in the data?", num(12000), [], [CSV]),
    ("v4", "csv", "How many rows are in the CSV file?", num(5), [], [CSV]),
    ("v5", "csv", "What is the total sales in the attached CSV?", num(90000), [], [CSV]),
    # images (3) and audio (2) -- require a vision/audio-capable live model
    ("i1", "image", "Which product has the highest units in this bar chart?", text("Product D"), [], [IMG]),
    ("i2", "image", "What is the total of all values in this chart?", num(600), [], [IMG]),
    ("i3", "image", "What is the difference between the highest and lowest bar in this chart?", num(120), [], [IMG]),
    ("au1", "audio", "What day is the meeting mentioned in this audio?", text("Monday"), [], [WAV]),
    ("au2", "audio", "What meeting room is mentioned in this recording?", text("Delta 204"), [], [WAV]),
]

ROUTING = [  # (id, split, prompt, expected, docs, atts)
    ("rt-f1", "train", "What is the capital of France?", text("Paris")),
    ("rt-f2", "train", "Which planet is known as the Red Planet?", text("Mars")),
    ("rt-f3", "train", "What is the freezing point of water in Fahrenheit?", num(32)),
    ("rt-f4", "validation", "Who painted the Mona Lisa?", text("Leonardo", "da Vinci")),
    ("rt-f5", "test", "What is the capital of Canada?", text("Ottawa")),
    ("rt-f6", "test", "How many continents are there?", text("seven", "7")),
    ("rt-a1", "train", "Calculate 48*25", num(1200)),
    ("rt-a2", "train", "What is 18% of 450?", num(81)),
    ("rt-a3", "validation", "Calculate (120 - 45) / 5", num(15)),
    ("rt-a4", "test", "What is nine squared minus four?", num(77)),
    ("rt-m1", "train", "Compound interest on ₹20,000 at 10% for 2 years compounded annually", num(4200)),
    ("rt-m2", "validation", "Simple interest on $5,000 at 4% for 6 years", num(1200)),
    ("rt-m3", "test", "Compound interest on ₹40,000 at 5% for 3 years compounded annually", num(6305)),
    ("rt-c1", "train", "Convert 3 km to meters", num(3000)),
    ("rt-c2", "train", "Convert 2 hours to seconds", num(7200)),
    ("rt-c3", "validation", "Convert 0 °C to Fahrenheit", num(32)),
    ("rt-c4", "test", "Convert 5 kg to pounds", num(11.0231, tol=0.001)),
    ("rt-e1", "train", "Explain the difference between RAM and ROM.", rubric([["volatile", "temporary"], ["read-only", "read only", "permanent", "non-volatile"]])),
    ("rt-e2", "train", "Explain how DNS resolves a domain name.", rubric([["resolver", "recursive"], ["ip", "address"], ["root", "tld", "authoritative"]])),
    ("rt-e3", "validation", "Explain what an API rate limit is and why services use it.", rubric([["request"], ["limit", "quota"], ["abuse", "overload", "fair", "protect"]])),
    ("rt-e4", "test", "Explain the difference between a process and a thread.", rubric([["memory", "address space"], ["share", "shared"]])),
    ("rt-r1", "train", "A shop sells pens at 3 for 45 rupees. How much do 12 pens cost?", num(180)),
    ("rt-r2", "train", "If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines take to make 100 widgets?", num(5)),
    ("rt-r3", "validation", "A car uses 6 liters per 100 km. How many liters for 250 km?", num(15)),
    ("rt-r4", "test", "Tom has twice as many apples as Sam. Together they have 18. How many does Tom have?", num(12)),
    ("rt-d1", "train", "According to the company policy, how many days of annual paid leave are allowed?", num(24), [POL]),
    ("rt-d2", "train", "According to the company policy, what is the project codename?", text("SilverOrbit-729"), [POL]),
    ("rt-d3", "validation", "According to the company policy, what is the probation period?", num(90), [POL]),
    ("rt-d4", "test", "According to the company policy, how many remote work days per month?", num(12), [POL]),
    ("rt-d5", "test", "According to the company policy, who is the head of HR?", ABSENT, [POL]),
    ("rt-dc1", "train", "According to the company policy, calculate the total training allowance for 4 employees.", num(100000), [POL]),
    ("rt-dc2", "validation", "Using the policy, compute the certification reimbursement for 10 employees.", num(185000), [POL]),
    ("rt-dc3", "test", "According to the company policy, what is the total certification reimbursement for 3 employees?", num(55500), [POL]),
    ("rt-v1", "train", "What is the total sales in the CSV?", num(90000), [], [CSV]),
    ("rt-v2", "validation", "Which month has the lowest sales in this CSV?", text("January"), [], [CSV]),
    ("rt-v3", "test", "What is the average sales in this CSV?", num(18000), [], [CSV]),
]


def case(t, split=None):
    id, *rest = t
    if split is None:
        cat, prompt, exp, *files = rest
    else:
        cat = None
        prompt, exp, *files = rest
    d = {"id": id, "prompt": prompt, "expected": exp, "documents": files[0] if files else [], "attachments": files[1] if len(files) > 1 else []}
    if cat:
        d["category"] = cat
    return d


def main():
    out = Path("datasets/evaluation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_v3.json").write_text(json.dumps({"name": "Smoke test (8 cases)", "version": "3.0", "description": "Fast end-to-end check; mostly local tools, 1 LLM case.",
                                                   "cases": [case(c) for c in SMOKE]}, indent=2, ensure_ascii=False))
    (out / "heldout_v3.json").write_text(json.dumps({"name": "Held-out evaluation (61 cases)", "version": "3.0",
                                                     "description": "Broad evaluation. Not used for classifier training or route-policy fitting. Image/audio cases need a multimodal live model; audio needs scripts/make_sample_audio.sh.",
                                                     "cases": [case(c) for c in HELDOUT]}, indent=2, ensure_ascii=False))
    rdir = Path("datasets/routing")
    rdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in ROUTING:
        id, split, prompt, exp, *files = t
        rows.append({"id": id, "split": split, "prompt": prompt, "expected": exp, "category": id.split("-")[1].rstrip("0123456789"),
                     "documents": files[0] if files else [], "attachments": files[1] if len(files) > 1 else []})
    (rdir / "routing_cases_v3.json").write_text(json.dumps({"version": "3.0", "description": "Route-policy collection cases with train/validation/test splits. Disjoint from heldout_v3 prompts.",
                                                            "cases": rows}, indent=2, ensure_ascii=False))
    print(f"smoke={len(SMOKE)} heldout={len(HELDOUT)} routing={len(ROUTING)}")


if __name__ == "__main__":
    main()
