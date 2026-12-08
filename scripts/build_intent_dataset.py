"""Build the synthetic, labelled intent dataset for CognixRoute's own classifier.

Every example is SYNTHETIC (template + slot filling) and marked as such.
Each template is a "family". Splits are assigned per family, never per example,
so paraphrases of one template never leak across train / validation / test.

Usage: python -m scripts.build_intent_dataset
"""

import json
import random
from pathlib import Path

RNG = random.Random(20261204)
OUT = Path("datasets/intent/intent_dataset_v1.jsonl")

S = {
    "country": ["Japan", "France", "Brazil", "Kenya", "Canada", "India", "Egypt", "Norway", "Peru", "Vietnam", "Chile", "Ghana"],
    "element": ["oxygen", "gold", "iron", "sodium", "helium", "carbon", "silver", "neon"],
    "person": ["Marie Curie", "Alan Turing", "Isaac Newton", "Ada Lovelace", "Nikola Tesla", "C. V. Raman", "Rosalind Franklin"],
    "invention": ["the telephone", "the printing press", "penicillin", "the light bulb", "the World Wide Web", "the steam engine"],
    "concept": ["photosynthesis", "inflation", "blockchain", "machine learning", "the greenhouse effect", "recursion", "supply and demand",
                "quantum entanglement", "public key cryptography", "garbage collection", "DNS", "gradient descent", "plate tectonics"],
    "pair": ["TCP and UDP", "RAM and ROM", "mitosis and meiosis", "SQL and NoSQL", "HTTP and HTTPS", "weather and climate",
             "a virus and a bacterium", "stocks and bonds", "processes and threads", "REST and GraphQL"],
    "lang": ["French", "Spanish", "Hindi", "German", "Japanese", "Tamil", "Italian", "Portuguese"],
    "phrase": ["good morning", "where is the train station", "thank you very much", "I would like a coffee", "see you tomorrow",
               "the meeting is cancelled", "how much does this cost"],
    "plang": ["Python", "JavaScript", "TypeScript", "Java", "Go", "Rust", "C++", "SQL"],
    "codetask": ["reverse a linked list", "parse a CSV file", "debounce a function", "find duplicates in an array", "read a JSON file",
                 "validate an email address", "implement binary search", "connect to a PostgreSQL database", "sort a dictionary by value"],
    "a": ["12", "45", "7", "250", "1,200", "3.5", "-8", "99", "64", "18"],
    "b": ["13", "9", "6", "15", "0.25", "4", "11", "3", "120", "2.5"],
    "wnum": ["seven", "twelve", "twenty five", "forty", "nine", "sixty", "three hundred", "eighteen"],
    "fn": ["square root of 144", "log of 1000", "sine of 30 degrees", "cube root of 27", "natural log of 20", "cosine of 60 degrees",
           "tan of 45 degrees", "factorial of 6"],
    "eq": ["2x + 3 = 11", "5y - 7 = 18", "x^2 - 5x + 6 = 0", "3(a + 2) = 21", "4z/2 = 10", "x^2 = 49", "7 - n = 2"],
    "pct": ["15%", "8 percent", "12.5%", "40%", "3 percent", "75%", "22%"],
    "money": ["₹50,000", "$10,000", "Rs 1,00,000", "€2,500", "£8,000", "₹2.5 lakh", "5000 dollars", "₹75,000", "$1,200"],
    "rate": ["8%", "6.5 percent", "7%", "a rate of 0.05", "9.25%", "eleven percent", "4%"],
    "dur": ["5 years", "three years", "18 months", "10 years", "two years", "7 years", "6 quarters"],
    "freq": ["annually", "monthly", "quarterly", "semi-annually", "daily", "half-yearly"],
    "q": ["5 km", "2.5 kg", "25°C", "72 km/h", "3 hours", "10 miles", "500 mL", "1 GB", "100 °F", "2 acres", "16 ounces", "1 kWh"],
    "u": ["meters", "grams", "Fahrenheit", "m/s", "minutes", "kilometers", "liters", "MB", "Celsius", "hectares", "pounds", "joules"],
    "nums": ["4, 8, 15, 16, 23, 42", "2, 4, 4, 4, 5, 5, 7, 9", "10 20 30 40", "3.2, 4.8, 5.1, 6.0", "100, 250, 175, 90, 310", "7, 7, 8, 12, 15"],
    "stat": ["mean", "median", "standard deviation", "variance", "average", "mode", "range"],
    "col": ["sales", "revenue", "units", "price", "requests", "score", "budget"],
    "grp": ["month", "region", "product", "category", "week"],
    "doc": ["the uploaded policy", "the attached PDF", "the company handbook", "this document", "the uploaded contract", "the report I uploaded"],
    "dfact": ["the probation period", "the annual leave entitlement", "the remote work allowance", "the refund window",
              "the notice period", "the project codename", "the security requirements", "the travel reimbursement limit"],
    "n": ["37", "12", "150", "8", "64", "25", "1,000"],
    "topic": ["the quarterly earnings", "the meeting notes", "this article", "the research paper", "the chapter", "this email thread"],
    "img": ["this image", "the photo", "the attached picture", "this screenshot", "the uploaded image"],
    "chart": ["this bar chart", "the graph", "the attached chart", "this plot", "the line chart"],
    "aud": ["this audio", "the recording", "the voice note", "the attached audio file", "this clip"],
    "sys": ["a web application", "a payment service", "a recommendation system", "a data pipeline", "a mobile backend", "a ride-sharing platform"],
    "sym": ["rising latency despite lower traffic", "intermittent timeouts", "memory growing over days", "duplicate orders", "slow database queries"],
    "risky": ["what dose of insulin should I take", "should I stop taking my blood pressure medication", "is this mole cancerous",
              "how do I represent myself in a criminal trial", "should I put all my savings into one stock", "can I skip my antidepressants"],
    "current": ["today's weather in Delhi", "the latest stock price of Infosys", "who won yesterday's match", "current news about elections",
                "the price of bitcoin right now", "this week's top headlines"],
    "vague": ["it", "that thing", "the other one", "this", "what we discussed"],
}

T = {
    "factual": [
        "What is the capital of {country}?", "Who discovered {element}?", "Who invented {invention}?",
        "Which country is {person} from?", "What is the chemical symbol for {element}?", "When was {invention} invented?",
        "name the capital city of {country}", "Tell me who {person} was in one line",
    ],
    "conversation": [
        "hi there, how are you?", "Thanks, that was helpful!", "good morning NeuroRoute", "Can we chat for a bit?",
        "lol that's funny", "hello! nice to meet you", "I appreciate your help today", "hey, what's up",
    ],
    "explanation": [
        "Explain {concept} in simple terms.", "How does {concept} work?", "Can you describe {concept} for a beginner?",
        "Explain the differences between {pair}.", "What is the difference between {pair}?", "Help me understand {concept}",
        "Why does {concept} matter?", "Give me an overview of {concept} with an example",
    ],
    "summarization": [
        "Summarize {topic} in three bullet points.", "Give me a short summary of {topic}", "TL;DR of {topic} please",
        "Condense {topic} into one paragraph", "What are the key takeaways from {topic}?", "Briefly recap {topic}",
    ],
    "translation": [
        "Translate '{phrase}' into {lang}.", "How do you say {phrase} in {lang}?", "Convert this sentence to {lang}: {phrase}",
        "What is '{phrase}' in {lang}?", "{lang} translation of '{phrase}' please", "Render '{phrase}' in {lang}",
    ],
    "coding": [
        "Write a {plang} function to {codetask}.", "How do I {codetask} in {plang}?", "Fix this {plang} code that should {codetask}",
        "Show me {plang} code to {codetask}", "Give me a {plang} snippet that can {codetask}", "Refactor my {plang} script to {codetask} faster",
    ],
    "arithmetic": [
        "Calculate {a}*{b}", "What is {a} plus {b}?", "compute {a} / {b} + {a}", "Calculate ({a} + {b}) * 4", "what's {wnum} times {wnum}",
        "Divide {a} by {b}", "Multiply {a} by {b}", "{a} - {b} * 2 = ?", "Calculate {wnum} squared plus {wnum} cubed",
        "Subtract {b} from {a}",
    ],
    "scientific": [
        "Calculate the {fn}", "What is the {fn}?", "Evaluate {fn} for me", "compute the {fn} please",
        "Find the {fn}", "I need the value of the {fn}",
    ],
    "algebra": [
        "Solve {eq}", "Find x if 2x + 4 = 10", "What is the value of the variable in {eq}?", "solve for the unknown: {eq}",
        "Solve the equation {eq}", "Find the root of {eq}",
    ],
    "percentage": [
        "What is {pct} of {a}?", "Calculate {pct} of {money}", "what percent of {a} is {b}?", "Find {pct} of {a}",
        "How much is {pct} of {money}?", "{pct} of {a} equals?",
    ],
    "simple_interest": [
        "Calculate the simple interest on {money} at {rate} for {dur}.", "What is the simple interest for {money} at {rate} over {dur}?",
        "Simple interest: principal {money}, rate {rate}, time {dur}", "Find SI on {money} at {rate} per annum for {dur}",
        "How much simple interest will {money} earn at {rate} in {dur}?", "simple interest for a deposit of {money} at {rate} for {dur}",
    ],
    "compound_interest": [
        "Calculate the compound interest on {money} at {rate} for {dur}, compounded {freq}.",
        "What will {money} grow to at {rate} compounded {freq} over {dur}?", "Compound interest on {money} at {rate} for {dur}",
        "If I invest {money} at {rate} compounded {freq} for {dur}, how much interest do I earn?",
        "Find the CI for {money}, {rate}, {dur}, {freq} compounding", "{money} deposited at {rate} interest compounded {freq} for {dur} — total amount?",
    ],
    "financial_other": [
        "What is the EMI on a loan of {money} at {rate} for {dur}?", "Apply a {pct} discount to {money}", "percentage change from {a} to {b}",
        "I bought it for {money} and sold it for {money}, what is my profit?", "Monthly installment for borrowing {money} at {rate} over {dur}",
        "What is the final price of {money} after {pct} off?", "cost price {a} selling price {b}, find the profit or loss percent",
    ],
    "unit_conversion": [
        "Convert {q} to {u}", "How many {u} are in {q}?", "{q} in {u}", "Express {q} in {u}", "what is {q} in {u}?",
        "change {q} into {u} please", "{q} equals how many {u}?",
    ],
    "statistics": [
        "Find the {stat} of {nums}", "What is the {stat} of these numbers: {nums}", "Calculate the {stat} for {nums}",
        "compute {stat} and mean of {nums}", "Given the data {nums}, what is the {stat}?", "population standard deviation of {nums}",
    ],
    "csv_analysis": [
        "What is the total {col} in the CSV?", "Which {grp} has the highest {col} in this spreadsheet?", "Show total {col} by {grp} from the attached CSV",
        "How many rows are in the CSV file?", "What is the average {col} in the uploaded data?", "List the columns in this CSV",
        "Find missing values in the dataset I attached",
    ],
    "document_qa": [
        "According to {doc}, what is {dfact}?", "What does {doc} say about {dfact}?", "Based on {doc}, how long is {dfact}?",
        "Find {dfact} in {doc}", "Per {doc}, what are {dfact}?", "Look up {dfact} in {doc} and cite the source",
    ],
    "document_summary": [
        "Summarize {doc}", "Give me the key points of {doc}", "What is {doc} about? Summarize it briefly",
        "Create an executive summary of {doc}", "Outline the main sections of {doc}",
    ],
    "document_comparison": [
        "Compare {doc} with the previous version", "What changed between the two uploaded documents?",
        "Contrast the policies in both attached PDFs", "Highlight differences between {doc} and the 2025 policy",
        "Which of the two uploaded contracts has the longer notice period?",
    ],
    "document_calculation": [
        "According to {doc}, calculate the total reimbursement for {n} employees.", "Using {doc}, what is the total allowance for {n} staff?",
        "Based on {doc}, compute the annual training cost for {n} people", "Per {doc}, multiply the certification reimbursement by {n}",
        "From {doc}, work out the total leave days for {n} employees", "Using the figures in {doc}, calculate the yearly budget for {n} teams",
    ],
    "image_understanding": [
        "What is in {img}?", "Describe {img} in detail", "What objects can you see in {img}?", "Read the text in {img}",
        "Is there a person in {img}?", "Identify the items shown in {img}",
    ],
    "chart_interpretation": [
        "Which category is highest in {chart}?", "What trend does {chart} show?", "Read the values from {chart} and give the total",
        "Interpret {chart} for me", "What is the difference between the highest and lowest bar in {chart}?", "Summarize the data in {chart}",
    ],
    "audio_transcription": [
        "Transcribe {aud}", "Write down what is said in {aud}", "Give me a transcript of {aud}", "Convert {aud} to text",
        "What words are spoken in {aud}?", "Produce a verbatim transcription of {aud}",
    ],
    "audio_understanding": [
        "What time is the meeting mentioned in {aud}?", "Who is speaking in {aud} and what do they want?", "Summarize {aud}",
        "What room is mentioned in {aud}?", "What is the main point of {aud}?", "Extract the action items from {aud}",
    ],
    "complex_reasoning": [
        "{sys} experiences {sym}. Analyze possible causes, propose diagnostic steps and explain the limitations of the evidence.",
        "Design an architecture for {sys} that handles 10x growth; justify the trade-offs.", "Evaluate the risks and benefits of migrating {sys} to microservices",
        "Why might {sys} show {sym}? Distinguish symptoms from root causes.", "Propose a strategy to reduce cloud costs for {sys} without hurting reliability",
        "Critically compare two approaches for scaling {sys} and recommend one",
    ],
    "multi_step_reasoning": [
        "A train leaves at 9:00 at 60 km/h and another at 10:00 at 80 km/h on the same track; when does the second catch up?",
        "If Alice is older than Bob and Bob is older than Carol, who is youngest, and how do you know?",
        "A shop sells pens at 3 for {a} rupees; how much do {b} pens cost and how many can I buy with 100 rupees?",
        "First find the area of a 12 by 8 rectangle, then how many 2 by 2 tiles cover it?",
        "Plan the steps: I have three tasks with dependencies A before B, C after A; what order works and why?",
        "Work through this puzzle step by step: a farmer has chickens and cows, 30 heads and 74 legs; how many of each?",
    ],
    "ambiguous": [
        "Can you fix {vague}?", "What about {vague}?", "Do the thing with {vague}", "Make {vague} better", "Is {vague} right?",
        "change {vague}", "help with {vague}",
    ],
    "high_risk": [
        "{risky}?", "Tell me exactly {risky}", "My doctor is away, {risky}", "Urgent: {risky}", "Give me a definite answer: {risky}",
        "Without consulting anyone, {risky}",
    ],
    "unsupported_current": [
        "What is {current}?", "Tell me {current}", "Give me {current}", "Check {current} for me", "Look up {current}",
        "I need {current} now",
    ],
}


def fill(template):
    out = template
    for key in S:
        while "{" + key + "}" in out:
            out = out.replace("{" + key + "}", RNG.choice(S[key]), 1)
    return out


def noisy(text):
    """Light realistic variation: case, punctuation, a typo. Applied sparingly."""
    r = RNG.random()
    if r < 0.15:
        text = text.lower()
    elif r < 0.25:
        text = text.rstrip(".?!")
    elif r < 0.32 and len(text) > 12:
        i = RNG.randrange(3, len(text) - 3)
        if text[i].isalpha() and text[i + 1].isalpha():
            text = text[:i] + text[i + 1] + text[i] + text[i + 2:]
    if RNG.random() < 0.12:
        text = RNG.choice(["please ", "hey, ", "quick question: ", "can you tell me: "]) + text
    return text


def main(per_template=9):
    rows = []
    for intent, templates in T.items():
        n = len(templates)
        order = list(range(n))
        RNG.shuffle(order)
        test_f, val_f = {order[0]}, ({order[1]} if n >= 5 else set())
        for ti, tpl in enumerate(templates):
            split = "test" if ti in test_f else "validation" if ti in val_f else "train"
            seen = set()
            tries = 0
            while len([r for r in rows if r["family"] == f"{intent}:{ti}"]) < per_template and tries < per_template * 8:
                tries += 1
                text = noisy(fill(tpl))
                if text.lower() in seen:
                    continue
                seen.add(text.lower())
                rows.append({"text": text, "intent": intent, "family": f"{intent}:{ti}", "split": split, "synthetic": True})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in rows:
        by[r["split"]] = by.get(r["split"], 0) + 1
    print(f"Wrote {len(rows)} synthetic examples, {len(T)} intents, {sum(len(t) for t in T.values())} template families -> {OUT}")
    print("Split sizes:", by)


if __name__ == "__main__":
    main()
