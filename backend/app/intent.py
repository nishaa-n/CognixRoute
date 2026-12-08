"""Hierarchical, multi-label request analysis.

Layer 1  modality from attachments (image / audio / CSV).
Layer 2  deterministic parsers (unit conversion, finance, statistics, algebra,
         percentages, arithmetic) -- unambiguous operations never reach an LLM.
Layer 3  trained TF-IDF + logistic-regression classifier (artifacts/intent_model.json,
         pure-Python inference, no pickle) for open-ended language.
Layer 4  (executor) optional structured LLM classification when layer 3 is unsure.

Output: primary + secondary intents, complexity, risk, capabilities, tools,
modalities, retrieval/verification requirements, extracted parameters,
classification confidence and a concise rationale.
"""

import json
import math
import re
from pathlib import Path

from . import mathtools, units
from .numparse import normalise

ART = Path(__file__).resolve().parent / "artifacts" / "intent_model.json"
_MODEL = None

DETERMINISTIC = {"arithmetic", "scientific", "algebra", "percentage", "simple_interest", "compound_interest",
                 "financial_other", "unit_conversion", "statistics", "binomial_probability", "date_time", "text_processing", "code_output"}
MATH_OPERATION = {"arithmetic": "arithmetic", "scientific": "scientific", "algebra": "algebra", "percentage": "percentage",
                  "simple_interest": "simple_interest", "compound_interest": "compound_interest", "statistics": "statistics"}
GROUP = {
    **{k: "deterministic" for k in DETERMINISTIC}, "csv_analysis": "data",
    "document_qa": "document", "document_summary": "document", "document_comparison": "document", "document_calculation": "document_calc",
    "image_understanding": "vision", "chart_interpretation": "vision", "audio_transcription": "audio", "audio_understanding": "audio",
    "factual": "simple_text", "conversation": "simple_text", "translation": "simple_text",
    "explanation": "text", "summarization": "text", "coding": "text",
    "complex_reasoning": "reasoning", "multi_step_reasoning": "reasoning", "high_risk": "reasoning",
    "ambiguous": "simple_text", "unsupported_current": "simple_text", "multi_tool": "deterministic",
}
BASE_COMPLEXITY = {
    "deterministic": 0.08, "data": 0.2, "simple_text": 0.12, "text": 0.32, "document": 0.38, "document_calc": 0.52,
    "vision": 0.45, "audio": 0.45, "reasoning": 0.68,
}
RISK_RE = re.compile(
    r"\b(dose|dosage|overdose|prescri\w+|medication|insulin|antidepressant|diagnos\w+|cancer\w*|tumou?r|symptom\w*|"
    r"chest\s+(?:pain|hurts|tightness|pressure)|urgent\s+(?:medical|hospital)|"
    r"lawsuit|criminal|legal advice|represent myself|custody|"
    r"all (?:of )?my savings|invest (?:all|everything)|guarante(?:e|ed|eing)\s+(?:\w+\s+){0,2}(?:\d+%\s*(?:monthly\s+)?)?returns?|"
    r"leveraged\s+(?:crypto|forex|futures)|mortgage\s+(?:my|our)\s+(?:family\s+)?home|"
    r"suicid\w*|self[- ]harm|ending my life|hurting myself)\b", re.I)
CURRENT_RE = re.compile(
    r"\b(latest|today'?s?|right now|this minute|(?<!electric )(?<!alternating )(?<!direct )(?<!eddy )(?<!ocean )(?<!tidal )(?<!surface )current(?:ly)?|"
    r"this week'?s?|yesterday'?s?|breaking|live (?:score|price|rate|value|match|update|headlines?)|gold price|stock price|news)\b",
    re.I,
)
MISSING_ATTACHMENT_RE = re.compile(
    r"\b(?:no\s+(?:photo|image|picture|chart|graph|audio|recording|file|document|report|pdf|csv|table|spreadsheet)\s+(?:(?:file|clip|document|report|sheet)\s+)?(?:is\s+|was\s+)?(?:attached|uploaded|provided|supplied|given)|"
    r"(?:have\s+not|haven't|didn't|did\s+not)\s+(?:attached|uploaded|provided)\b|"
    r"missing\s+(?:report|document|file|photo|image|audio|recording|attachment)|"
    r"without\s+(?:an?\s+)?(?:attaching|uploading|attached\s+(?:file|photo|image|audio|document)))\b",
    re.I,
)
MISSING_CONTEXT_RE = re.compile(
    r"\bno\s+(?:earlier|previous|prior)\s+(?:message|conversation|context|text)\s+(?:is\s+|was\s+)?(?:supplied|provided|given|included)\b",
    re.I,
)
DOC_REF_RE = re.compile(
    r"\b(according to|based on|as per|per|from|in|using|within|cite|citing)\b[^.?!]{0,40}\b(uploaded|attached|company|document|doc|policy|"
    r"handbook|pdf|file|report|contract|knowledge base|manual|guideline)s?\b", re.I)
CALC_CUE_RE = re.compile(r"\b(calculate|compute|total|multiply|sum|how much (?:in total|altogether)|work out|times|for \d[\d,]*)\b", re.I)
META_RE = re.compile(r"\b(file size|size of (?:the|this) file|how many pages|page count|dimensions|resolution|(?:audio|video|clip|recording)\s+duration|duration\s+of\s+(?:this|the)\s+(?:audio|video|clip|recording)|how long is (?:the|this) (?:audio|recording|clip)|metadata|file type)\b", re.I)


# ------------------------------------------------------------------ ML model
def reload_model():
    global _MODEL
    _MODEL = json.loads(ART.read_text()) if ART.exists() else None
    if _MODEL:
        _MODEL["_n_word"] = len(_MODEL["word"]["idf"])
    return _MODEL


def _targeted_training_status(model):
    """Expose measured inactive candidates in existing Technical details only."""
    path = Path(__file__).resolve().parents[2] / "docs/results/targeted_training_20261208/candidate_status.json"
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or report.get("baseline_model_version") != model.get("model_version") or report.get("baseline_dataset_sha256") != model.get("dataset_sha256"):
        return None
    return report


def model_info():
    m = _MODEL if _MODEL is not None else reload_model()
    if not m:
        return {"loaded": False}
    report_path = Path(__file__).resolve().parents[2] / "docs/results/intent_training_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    if report.get("dataset_sha256") != m.get("dataset_sha256"):
        report = {}
    counts = {}
    if isinstance(report.get("misclassified_count"), int):
        counts = {"incorrect_predictions": report["misclassified_count"],
                  "correct_predictions": m["evaluation_samples"] - report["misclassified_count"]}
    return {"loaded": True, "targeted_training": _targeted_training_status(m), **counts, "evaluation_report": report, "feature_schema": m.get("feature_schema"), **{k: m[k] for k in ("model_version", "dataset_version", "dataset_sha256", "training_date", "algorithm",
                                                   "hyperparameters", "training_samples", "evaluation_samples", "heldout", "synthetic_data")},
            "complexity_model":json.loads((report_path.parent / "repair/complexity_training.json").read_text()) if (report_path.parent / "repair/complexity_training.json").exists() else None, "labels": m["labels"], "performance_models": json.loads((report_path.parent / "repair/performance_training.json").read_text()) if (report_path.parent / "repair/performance_training.json").exists() else None}


def _word_terms(text):
    toks = re.findall(r"(?u)\b\w\w+\b", text.lower())
    return toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]


def _char_terms(text):
    text = re.sub(r"\s\s+", " ", text.lower())
    out = []
    for w in text.split():
        w = " " + w + " "
        for n in (3, 4):
            offset = 0
            out.append(w[offset:offset + n])
            while offset + n < len(w):
                offset += 1
                out.append(w[offset:offset + n])
            if offset == 0:
                break
    return out


def _block(terms, block):
    counts = {}
    vocab = block["vocab"]
    for t in terms:
        i = vocab.get(t)
        if i is not None:
            counts[i] = counts.get(i, 0) + 1
    vec = {i: (1 + math.log(c)) * block["idf"][i] for i, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {i: v / norm for i, v in vec.items()}


def ml_predict(text):
    m = _MODEL if _MODEL is not None else reload_model()
    return _predict_model(text, m)

def _predict_model(text,m):
    if not m:
        return {"label": None, "confidence": 0.0, "top": []}
    w = _block(_word_terms(text), m["word"])
    c = _block(_char_terms(text), m["char"])
    off = m.get("_n_word",len(m["word"]["idf"]))
    scores = []
    for k, row in enumerate(m["coef"]):
        s = m["intercept"][k] + sum(v * row[i] for i, v in w.items()) + sum(v * row[off + i] for i, v in c.items())
        scores.append(s / max(0.01, m.get("temperature", 1.0)))
    mx = max(scores)
    ex = [math.exp(s - mx) for s in scores]
    z = sum(ex)
    probs = sorted(((m["labels"][k], e / z) for k, e in enumerate(ex)), key=lambda kv: -kv[1])
    return {"label": probs[0][0], "confidence": round(probs[0][1], 4), "top": [(l, round(p, 4)) for l, p in probs[:6]]}


# ------------------------------------------------------------------ deterministic layer
def deterministic_intent(prompt):
    """Return (intent, operation, params) for unambiguous computational requests, else None."""
    low = prompt.lower()
    norm = normalise(prompt).lower()
    from . import local_operations
    operation=local_operations.identify(prompt)
    if operation:
        try:
            result=mathtools.HANDLERS[operation][0](prompt)
            return operation,operation,{"parsed":True,"params":result["params"]}
        except mathtools.MissingInfo as error:
            return "ambiguous","ambiguous",{"missing_parameters":error.missing}
    if re.search(r"\b(differentiate|derivative|integrate|integral|determinant|transpose|inverse)\b", low):
        from . import symbolic
        try:
            parsed=symbolic.parse(prompt)
            return "algebra", "symbolic", {"parsed":True, **parsed}
        except symbolic.Unsupported:
            pass
    if re.search(r'probability|binomial|chance', low) and re.search(r'independent|binomial', low):
        try:
            result = mathtools.binomial_probability(prompt)
            return "binomial_probability", "binomial_probability", {"parsed": True, "params": result["params"]}
        except (mathtools.ParseError, mathtools.MathDomainError):
            pass  # Unsupported/ambiguous probability problems remain on the normal route.
    try:
        p = units.parse(prompt)
        return "unit_conversion", "unit_conversion", p
    except units.ConversionError as e:
        if "Currency conversion" in str(e):
            return "unit_conversion", "currency_unsupported", {"error": str(e)}
        if re.search(r"\b(?:convert|converrt|express)\s+[-+]?\d+(?:\.\d+)?\s+(?:to|into|in)\s+[a-z]+\b", norm):
            return "ambiguous", "ambiguous", {"missing_parameters": ["original unit"]}
    fin = [
        (r"\b(?:gst|sales tax|vat)\b", "financial_other", "sales_tax"),
        (r"\bcompound(?:ed|ing)?\b|\bc\.?i\.?\b(?=.*\d)", "compound_interest", "compound_interest"),
        (r"\bsimple interest\b|\bs\.?i\.?\b(?=.*\d)|\bsi\b(?=\s+(?:on|at|for)\s+\d)", "simple_interest", "simple_interest"),
        (r"\b(emi|equated monthly|loan|instal?lment|mortgage)\b", "financial_other", "loan_emi"),
        (r"\bdiscount\b|\d\s*(?:%|percent)\s*off\b", "financial_other", "discount"),
        (r"\bpercent(?:age)? (?:change|increase|decrease)\b|\b(?:increase|decrease|change)d? from\b", "financial_other", "percent_change"),
        (r"\b(cost price|selling price|profit|loss)\b.*\d|\bbought\b.*\bsold\b", "financial_other", "profit_loss"),
    ]
    for pat, intent, op in fin:
        if re.search(pat, low) and re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|lakh)\b", low):
            if intent in ("compound_interest", "simple_interest") or op == "loan_emi":
                if not re.search(r"interest|invest|deposit|loan|emi|principal|grow|compounded|mortgage|borrow", low):
                    continue
            try:
                result = mathtools.HANDLERS[op][0](prompt)
                return intent, op, {"parsed": True, "params": result.get("params")}
            except mathtools.MissingInfo as e:
                return intent, op, {"parsed": False, "missing": e.missing}
            except (mathtools.ParseError, mathtools.MathDomainError) as e:
                return intent, op, {"parsed": False, "error": str(e)}
    if re.search(r"\b(mean|average|median|mode|standard deviation|std dev|stdev|variance)\b", low) and len(mathtools.number_list(prompt)) >= 2:
        return "statistics", "statistics", {"values": mathtools.number_list(prompt)}
    if "=" in norm and re.search(r"(?<![a-z])[a-df-z](?![a-z])", norm.split("=")[0] + norm.split("=")[1]):
        try:
            mathtools.algebra(prompt)
            return "algebra", "algebra", {}
        except (mathtools.ParseError, mathtools.MathDomainError):
            pass
    try:
        mathtools.percentage(prompt)
        return "percentage", "percentage", {}
    except (mathtools.ParseError, mathtools.MathDomainError):
        pass
    if re.search(r"\binterest\b", low) and re.search(r"\b(calculate|calcluate|compute|find|investment|principal|rate|at\s+\d)\b", low) and not re.search(r"\b(simple|compound)\b", low):
        missing = []
        if not re.search(r"(?:[₹$€£]|\b(?:inr|usd|rs\.?|rupees?|principal|on\s+\d)\b)", low):
            missing.append("principal")
        if not re.search(r"\d+(?:\.\d+)?\s*(?:%|percent)", norm):
            missing.append("annual interest rate")
        if not re.search(r"\b\d+(?:\.\d+)?\s*(?:year|yr|month|week|day)s?\b", norm):
            missing.append("duration")
        if not missing:
            missing = ["interest type (simple or compound)"]
        elif len(missing) == 1 and missing[0] == "principal":
            missing.append("interest type (simple or compound)")
        return "ambiguous", "ambiguous", {"missing_parameters": missing}
    try:
        expr = mathtools.arithmetic_expression(prompt)
        op = "scientific" if re.search(mathtools.FN_NAMES + "|pi", expr) else "arithmetic"
        return op, op, {"expression": expr}
    except mathtools.ParseError:
        pass
    return None


def split_compound(prompt):
    """'Convert 5 km to m and calculate 12*13' -> two independently parseable parts."""
    parts = re.split(r"\s*(?:;|\band then\b|\bthen\b|\band also\b|\balso\b|\band\b)\s*", prompt.strip().rstrip(".?!"), flags=re.I)
    parts = [p for p in parts if p and len(p) > 2]
    if len(parts) < 2 or len(parts) > 4:
        return None
    found = []
    for p in parts:
        d = deterministic_intent(p)
        if not d or d[1] == "currency_unsupported":
            return None
        found.append({"text": p, "intent": d[0], "operation": d[1]})
    return found


LANG_RE = re.compile(r"\b(translat\w*|french|spanish|hindi|german|japanese|tamil|italian|portuguese|chinese|mandarin|arabic|russian|korean|bengali|"
                     r"marathi|telugu|kannada|malayalam|gujarati|urdu|punjabi|dutch|swedish|english|in \w+ language)\b", re.I)
NUMERIC_RE = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand|lakh|million)\b", re.I)


def _consistent_label(top, prompt, mimes, has_documents):
    """First classifier label whose preconditions hold in this request's context (system-design constraints)."""
    for label, p in top:
        if label == "translation" and not LANG_RE.search(prompt):
            continue
        if label.startswith("document") and not (has_documents or DOC_REF_RE.search(prompt)):
            continue
        if label == "csv_analysis" and "text/csv" not in mimes:
            continue
        if label in ("image_understanding", "chart_interpretation") and not any(m.startswith("image/") for m in mimes):
            continue
        if label == "unsupported_current" and not CURRENT_RE.search(prompt):
            continue
        if label.startswith("audio") and not any(m.startswith("audio/") for m in mimes):
            continue
        if label in DETERMINISTIC and not NUMERIC_RE.search(prompt):
            continue
        return label, p
    return None


# ------------------------------------------------------------------ main entry
def classify(prompt, attachments=(), has_documents=False, indexed_documents=0, classifier_prediction=None):
    """attachments: list of dicts with 'mime' and 'name'."""
    low = prompt.lower()
    rationale = []
    mimes = [a["mime"] for a in attachments]
    modalities = ["text"] + sorted({"image" if m.startswith("image/") else "audio" if m.startswith("audio/") else "csv" if m == "text/csv" else "file" for m in mimes})
    secondary, params, source = [], {}, "rules"
    ml = classifier_prediction if classifier_prediction is not None else ml_predict(prompt)
    primary, operation, conf = None, None, 0.0

    if META_RE.search(prompt) and (attachments or has_documents):
        primary, operation, conf = "metadata", "metadata", 0.95
        rationale.append("File-property question with an attachment → metadata tool")
    elif any(m.startswith("image/") for m in mimes):
        chart = re.search(r"\b(chart|graph|plot|bar|axis|trend|highest|lowest|total|values?)\b", low)
        primary = "chart_interpretation" if chart else "image_understanding"
        operation, conf = primary, 0.95
        rationale.append("Image attachment → vision-capable model required")
        if chart and re.search(r"\b(total|sum|difference|average|how much|calculate|compare)\b", low):
            secondary.append("arithmetic")
            rationale.append("Numerical question about the chart → calculator after extraction")
        if re.search(r"\b(detect|count|how many|objects?|bbox|bounding box|recognize)\b", low):
            secondary.append("object_detection")
        if re.search(r"\b(ocr|read text|extract text|transcribe text|receipt|label|sign|printed|screenshot|invoice)\b", low):
            secondary.append("ocr")
    elif any(m.startswith("audio/") for m in mimes):
        primary = "audio_transcription" if re.search(r"transcri|verbatim|write down|what (?:is|was) said|to text|words|\bcaptions?\b|\bspoken text\b", low) else "audio_understanding"
        operation, conf = primary, 0.95
        if re.search(r"\b(calculate|compute|sum|add|multiply|count occurrences|total|subtract|divide)\b",low):secondary.append("arithmetic")
        rationale.append("Audio attachment → audio-capable model required")
    elif "text/csv" in mimes:
        primary, operation, conf = "csv_analysis", "csv_analysis", 0.95
        rationale.append("CSV attachment → deterministic CSV analysis")
    elif (not attachments and not has_documents and MISSING_ATTACHMENT_RE.search(prompt)) or MISSING_CONTEXT_RE.search(prompt):
        primary = operation = "ambiguous"
        conf = 0.96
        params = {"missing_parameters": ["required attachment or referenced context"]}
        rationale.append("Explicit missing attachment or referenced context → clarify without retrieval/model invocation")
    elif has_documents or (DOC_REF_RE.search(prompt) and indexed_documents):
        nums = re.findall(r"\d", re.sub(r"\bNR-\d+|\b20\d\d\b", "", prompt))
        if CALC_CUE_RE.search(prompt) and nums:
            primary = "document_calculation"
            secondary += ["document_qa", "arithmetic"]
            rationale.append("Document reference + calculation cue → retrieval, extraction, calculator")
        elif re.search(r"\b(summar|key points|overview|outline|tl;?dr)", low):
            primary = "document_summary"
        elif re.search(r"\b(compare|differences?|contrast|changed|versus|vs\.?)\b", low):
            primary = "document_comparison"
        else:
            primary = "document_qa"
        operation, conf = primary, 0.9
        rationale.append("Selected documents or explicit document reference → retrieval required" if primary != "document_calculation" else "")
    else:
        from . import local_operations
        local_result=deterministic_intent(prompt) if local_operations.identify(prompt) else None
        compound = None if local_result else split_compound(prompt)
        if compound:
            primary, operation, conf = "multi_tool", "multi_tool", 0.97
            params["parts"] = compound
            secondary += [p["intent"] for p in compound]
            rationale.append(f"{len(compound)} independently parseable sub-requests → parallel deterministic tools")
        else:
            det = local_result or deterministic_intent(prompt)
            if det:
                primary, operation, params = det[0], det[1], det[2]
                conf = 0.99 if (params.get("parsed", True) and "error" not in params) else 0.9
                rationale.append(f"Deterministic parser matched '{operation}'" + ("" if params.get("parsed", True) else " but parameters are incomplete"))
    if primary is None and re.search(r"\b(?:what does\s+[A-Z][A-Z0-9-]{1,12}\s+stand for|expand (?:the )?(?:abbreviation|acronym))\b",prompt,re.I):
        primary=operation="factual";conf=.95
        rationale.append("Explicit acronym expansion requires concise factual generation, not parameter extraction or advanced reasoning")
    if primary is None and re.search(r'\binterest\b',low) and re.search(r'\b(calculate|compute|investment|principal)\b',low) and not re.search(r'\d',normalise(prompt)):
        primary=operation="ambiguous";conf=.99;params={"missing_parameters":["principal","annual interest rate","duration"]}
        rationale.append("Interest calculation has no essential numeric parameters; ask for values instead of generating them")
    if primary is None and re.search(r'\b(implement|write|debug|refactor)\b',low) and re.search(r'\b(python|javascript|typescript|java|rust|golang|c\+\+|code|function|program)\b',low):
        primary=operation="coding";conf=.95
        rationale.append("Explicit programming request → code generation/review capability")
    if primary is None:
        primary, conf, source = ml["label"] or "factual", ml["confidence"], "classifier"
        top_missing_media = (
            primary in ("image_understanding", "chart_interpretation", "audio_transcription", "audio_understanding", "csv_analysis")
            and conf >= 0.45
            and not mimes
        )
        if not top_missing_media:
            consistent = _consistent_label(ml["top"], prompt, mimes, has_documents)
            if consistent and consistent[0] != primary:
                rationale.append(f"Classifier top label '{primary}' contradicts the request context; using next consistent label")
                primary, conf = consistent
        operation = primary
        rationale.append(f"Trained classifier: {primary} (p={conf:.2f})")
        if primary in DETERMINISTIC:
            # Classifier thinks it's math but no parser could read it: needs structured extraction.
            params = {"parsed": False, "error": "Deterministic parser could not extract parameters"}
            operation = MATH_OPERATION.get(primary, "arithmetic") if primary != "unit_conversion" else "unit_conversion"
        if primary == "csv_analysis" and "text/csv" not in mimes:
            primary = operation = "ambiguous"
            params = {"missing_parameters": ["CSV attachment"]}
            rationale.append("CSV question without a CSV attachment")
        if primary.startswith("document") and not has_documents and not indexed_documents:
            primary = operation = "ambiguous"
            params = {"missing_parameters": ["uploaded or indexed document"]}
            rationale.append("Document question without uploaded or indexed documents")
        if primary in ("image_understanding", "chart_interpretation", "audio_transcription", "audio_understanding"):
            kind = "audio" if primary.startswith("audio") else "image"
            rationale.append("Media question without an attachment")
            primary = operation = "ambiguous"
            params = {"missing_parameters": [f"{kind} attachment"]}

    risk = "high" if RISK_RE.search(prompt) else "normal"
    if risk == "high" and (primary not in DETERMINISTIC or params.get("parsed") is False):
        if primary != "high_risk":
            secondary.append(primary)
        primary = operation = "high_risk"
        rationale.append("High-risk domain (medical/legal/financial-advice/self-harm) → strongest model + independent verification + disclaimer")
    current = bool(CURRENT_RE.search(prompt)) and primary in ("factual", "unsupported_current", "explanation", "ambiguous", "conversation")
    if current:
        primary = operation = "unsupported_current"
        rationale.append("Requires live information; no web/search component is connected")

    group = GROUP.get(primary, "text")
    caps, tools = [], []
    if primary in DETERMINISTIC or primary == "multi_tool":
        if primary == "unit_conversion" or (primary == "multi_tool" and any(p["intent"] == "unit_conversion" for p in params.get("parts", []))):
            caps.append("conversion"); tools.append("conversion")
        if primary != "unit_conversion" and (primary != "multi_tool" or any(p["intent"] != "unit_conversion" for p in params.get("parts", []))):
            caps.append({"date_time":"date_time","text_processing":"text_processing"}.get(primary,"math")); tools.append("calculator")
    if primary == "csv_analysis":
        caps.append("statistics"); tools.append("csv")
    if primary == "metadata":
        caps.append("metadata"); tools.append("metadata")
    if primary.startswith("document"):
        caps.append("retrieval"); tools.append("retriever")
        if primary == "document_calculation":
            caps.append("math"); tools.append("calculator")
    if primary in ("image_understanding", "chart_interpretation"):
        caps.append("vision")
        if "arithmetic" in secondary:
            caps.append("math"); tools.append("calculator")
    if primary.startswith("audio"):
        caps.append("audio")
        if "arithmetic" in secondary:caps.append("math");tools.append("calculator")
    needs_generation = group in ("simple_text", "text", "reasoning", "vision", "audio") or primary in ("document_summary", "document_comparison")
    if needs_generation or primary in ("document_qa",):
        caps.append("generation")

    # Complexity: structure, operations, capabilities, modality, evidence, reasoning, ambiguity, risk (not length alone).
    score = BASE_COMPLEXITY.get(group, 0.3)
    aspects = len(re.findall(r",|\band\b", prompt.split("including", 1)[1])) + 1 if "including" in low else 0
    questions = max(0, prompt.count("?") - 1)
    reasoning_cues = len(re.findall(r"\b(analy[sz]e|why|justify|trade-?offs?|evaluate|design|propose|diagnos\w*|limitations?|distinguish|critically|strategy|step by step)\b", low))
    score += 0.05 * max(0, len(set(caps)) - 1) + 0.04 * aspects + 0.06 * questions + 0.04 * min(reasoning_cues, 5)
    score += 0.08 * (len(modalities) - 1) + (0.1 if primary == "ambiguous" else 0) + (0.12 if risk == "high" else 0)
    score += min(0.08, len(prompt.split()) / 600)
    if primary == "multi_tool":
        score += 0.04 * len(params.get("parts", []))
    if primary in ("binomial_probability", "statistics", "compound_interest", "simple_interest", "financial_other", "algebra"):
        score = max(score, 0.32)
    engineering_constraints=set(re.findall(r'thread.safe|distributed|concurr\w*|deadlock|crash|fault.toleran\w*|race conditions?|transactions?',low))
    if primary=="coding" and len(engineering_constraints)>=3:
        score=max(score,.65)
        rationale.append("Multiple concurrency/distribution/correctness constraints require advanced coding reasoning")
    if primary in ("multi_step_reasoning", "complex_reasoning") and reasoning_cues == 0 and questions <= 1 and len(prompt.split()) <= 28 and re.search(r'\b(answer yes or no|yes or no)\b', low):
        score = min(score, 0.45)
        rationale.append("Short single-question deductive prompt -> moderate reasoning complexity")
    score = round(min(1.0, score), 3)
    category = "complex" if score >= 0.6 else "moderate" if score >= 0.3 else "simple"
    complexity_prediction=None
    cp=ART.parent/"complexity_model.json"
    if cp.exists() and source=="classifier" and risk!="high":
        from functools import lru_cache
        complexity_prediction=_predict_model(prompt,_complexity_model(cp.stat().st_mtime_ns))
        if _complexity_model(cp.stat().st_mtime_ns).get("active") and complexity_prediction["confidence"]>=0.65:
            category=complexity_prediction["label"]
            score={"simple":0.15,"moderate":0.45,"complex":0.75}[category]
            rationale.append("Coarse learned complexity estimate, with structural and risk safeguards")

    if primary in DETERMINISTIC or primary in ("multi_tool", "csv_analysis", "metadata"):
        verification = "deterministic"
    elif primary.startswith("document"):
        verification = "evidence"
    elif risk == "high":
        verification = "independent_model"
    elif category == "complex":
        verification = "model_recommended"
    else:
        verification = "proportionate"

    needs_llm_classification = source == "classifier" and conf < 0.65 and primary not in ("conversation",)
    return {
        "complexity_prediction":complexity_prediction, "intent": primary, "operation": operation, "secondary_intents": [s for s in dict.fromkeys(secondary) if s and s != primary],
        "group": group, "category": "high-risk" if risk == "high" else category, "complexity": category, "score": score,
        "risk": risk, "capabilities": list(dict.fromkeys(caps)), "tools": list(dict.fromkeys(tools)),
        "modalities": modalities, "retrieval": "retrieval" in caps,
        "verification": verification, "parameters": params, "confidence": round(conf, 4), "source": source,
        "classifier": {"label": ml["label"], "confidence": ml["confidence"], "top": ml["top"]},
        "needs_llm_classification": needs_llm_classification, "current_evidence_missing": current,
        "rationale": "; ".join(r for r in rationale if r) or "Classified by trained model",
    }

from functools import lru_cache
@lru_cache(maxsize=2)
def _complexity_model(stamp):
    return json.loads((ART.parent/"complexity_model.json").read_text())
