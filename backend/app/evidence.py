"""Document evidence: local extraction, extractive answers, grounding checks, chart arithmetic."""

import json
import math
import re

from . import storage
from .numparse import normalise, fmt, clean_number, detect_currency, NUM

CALC_WORDS = set("calculate compute total sum multiply work out find cite source verify verification calculation how much many what is "
                 "the for of according to company policy document uploaded attached using based per give me please allowed provided stated".split())
ABSENT = "The uploaded document does not contain this information."


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


DOC_QUALIFIERS = {storage._stem(w) for w in (
    "note manual directive bulletin standard guideline handbook specification report summary section file "
    "protocol contract agreement charter addendum schedule sheet "
    "inr usd eur gbp rs second seconds minute minutes hour hours day days week weeks month months year years percent"
).split()}


def _query_content_terms(query):
    terms=[t for t in storage.query_terms(query) if t not in {storage._stem(w) for w in CALC_WORDS} and not t.isdigit()]
    # Strip generic document container nouns and currency/time unit words when substantive subject terms remain
    stripped=[t for t in terms if t not in DOC_QUALIFIERS]
    if len(stripped)>=2:
        terms=stripped
    # A generic monetary field qualifier is not a missing named entity. Keep
    # subject and time-period terms; returned evidence remains a verbatim quote.
    if re.search(r'reimburs|allowance|fee|price',query,re.I) and len(set(terms)-{'limit','amount'})>=2:
        terms=[t for t in terms if t not in {'limit','amount'}]
    return terms


def evidence_answer(query, hits, ids):
    """Extractive answer: best-matching sentence that covers the most specific query term."""
    terms = _query_content_terms(query)
    if not hits or not terms:
        return {"answer": ABSENT, "found": False, "reason": "no relevant passages" if not hits else "no content terms in question"}
    ranked, df = storage.idf_rank(terms, ids)
    rarest = ranked[0]
    best = None
    for h in hits:
        for s in _sentences(h["text"]):
            st = set(storage.query_terms(s))
            cov = len(st & set(terms)) / len(set(terms))
            weight = sum(1 / (1 + df.get(t, 0)) for t in set(terms) & st)
            score = weight + cov
            if best is None or score > best[0]:
                best = (score, cov, s, h, rarest in st)
    if not best or not best[4] or best[1] < 0.34:
        missing = [t for t in terms if df.get(t, 0) == 0]
        return {"answer": ABSENT, "found": False, "missing_terms": missing,
                "reason": f"no passage mentions '{rarest}'" if df.get(rarest, 0) == 0 else "no sentence sufficiently matches the question"}
    _, cov, sent, h, _ = best
    return {"answer": f"{sent} {h['citation']}", "found": True, "sentence": sent, "citation": h["citation"], "coverage": round(cov, 3),
            "chunk_id": h["chunk_id"]}


def _amounts(sentence):
    out = []
    s = normalise(sentence)
    for m in re.finditer(rf"((?:₹|\$|€|£|rs\.?\s*|inr\s*|usd\s*)?)\s*({NUM})\s*(%|percent|days?|months?|years?|hours?|employees?)?", s, re.I):
        val = float(m.group(2))
        out.append({"value": val, "currency": bool(m.group(1).strip()), "unit": (m.group(3) or "").lower(), "span": m.group(0).strip()})
    return out


def extract_quantity(query, hits, ids):
    """Find the document quantity the calculation needs and the multiplier from the question."""
    qn = normalise(query)
    q_nums = [float(x) for x in re.findall(rf"(?<![\w-]){NUM}(?![\w-])", re.sub(r"\b(?:19|20)\d\d\b|NR-\d+", "", qn))]
    terms = _query_content_terms(query)
    terms = [t for t in terms if t not in ("employe", "employee", "staff", "people", "person", "team", "member")]
    if not hits:
        return {"found": False, "reason": "no relevant passages retrieved"}
    ranked, df = storage.idf_rank(terms, ids) if terms else ([], {})
    best = None
    for h in hits:
        for s in _sentences(h["text"]):
            amts = [a for a in _amounts(s) if a["value"] not in q_nums or a["currency"]]
            amts = [a for a in amts if not re.fullmatch(r"(?:19|20)\d\d", str(int(a["value"])) if a["value"].is_integer() else "")]
            if not amts:
                continue
            st = set(storage.query_terms(s))
            overlap = st & set(terms)
            score = sum(1 / (1 + df.get(t, 0)) for t in overlap) + 0.5 * any(a["currency"] for a in amts)
            if overlap and (best is None or score > best[0]):
                best = (score, s, h, amts, overlap)
    if not best:
        return {"found": False, "reason": "no passage states a quantity matching the question terms", "terms": terms}
    _, sent, h, amts, overlap = best
    amt = next((a for a in amts if a["currency"]), amts[0])
    currency = detect_currency(sent) if amt["currency"] else None
    multiplier = None
    m = re.search(rf"\bfor\s+({NUM})\b", qn) or re.search(rf"\b({NUM})\s+(?:employees?|staff|people|persons?|members?|teams?|users?|units?)\b", qn, re.I)
    if m:
        multiplier = float(m.group(1))
    elif q_nums:
        multiplier = q_nums[0]
    operation = "multiply" if multiplier is not None else "lookup"
    return {"found": True, "value": amt["value"], "currency": currency, "unit": amt["unit"], "span": amt["span"], "sentence": sent,
            "citation": h["citation"], "chunk_id": h["chunk_id"], "multiplier": multiplier, "operation": operation,
            "matched_terms": sorted(overlap)}


def compute_quantity(p):
    if not p.get("found"):
        raise LookupError(p.get("reason", "evidence not found"))
    v = p["value"]
    if p["operation"] == "multiply":
        result = clean_number(round(v * p["multiplier"], 10))
        steps = [f"Document value: {fmt(clean_number(v), 2, p.get('currency'))} {p['citation']}",
                 f"Multiplier from question: {fmt(clean_number(p['multiplier']))}",
                 f"{fmt(clean_number(v), 2, p.get('currency'))} × {fmt(clean_number(p['multiplier']))} = {fmt(result, 2, p.get('currency'))}"]
    else:
        result = clean_number(v)
        steps = [f"Document value: {fmt(result, 2, p.get('currency'))} {p['citation']}"]
    return {"operation": "document_calculation", "value": result, "formatted": fmt(result, 2, p.get("currency")) if p.get("currency") else fmt(result, 4),
            "params": p, "steps": steps, "formula": "document value × multiplier" if p["operation"] == "multiply" else "document lookup"}


def verify_quantity(r):
    p = r["params"]
    expected = p["value"] * p["multiplier"] if p["operation"] == "multiply" else p["value"]
    grounded = any(abs(a["value"] - p["value"]) < 1e-9 for a in _amounts(p["sentence"]))
    return {"passed": math.isclose(expected, float(r["value"]), rel_tol=1e-12, abs_tol=1e-9) and grounded,
            "method": "recompute product and confirm the operand appears verbatim in the cited sentence"}


def _num_set(text):
    s = normalise(text)
    return {clean_number(round(float(x), 6)) for x in re.findall(rf"(?<![\w.]){NUM}", s)}


def verify_grounding(answer, hits, extra_numbers=()):
    """Citations must be real retrieved labels; numbers in the answer must appear in evidence or tool outputs."""
    labels = {h["citation"] for h in hits}
    labels |= {re.sub(r",[^\]]*\]$", "]", h["citation"]) for h in hits}
    cited = set(re.findall(r"\[[^\[\]]+\]", answer))
    invalid = [c for c in cited if c not in labels and re.sub(r",[^\]]*\]$", "]", c) not in labels]
    absent_claim = ABSENT.lower()[:40] in answer.lower() or "do not contain" in answer.lower() or "does not provide" in answer.lower()
    evidence_nums = set()
    for h in hits:
        evidence_nums |= _num_set(h["text"])
    evidence_nums |= {clean_number(round(float(x), 6)) for x in extra_numbers}
    ans_nums = _num_set(re.sub(r"\[[^\]]*\]", "", answer))
    ungrounded = sorted(n for n in ans_nums if n not in evidence_nums and not (isinstance(n, int) and n < 10))
    checks = {
        "citations_present": bool(cited) or absent_claim,
        "citations_valid": not invalid,
        "numbers_grounded": not ungrounded,
        "absent_claim": absent_claim,
    }
    passed = checks["citations_valid"] and checks["numbers_grounded"] and checks["citations_present"]
    return {"passed": passed, "checks": checks, "invalid_citations": invalid, "ungrounded_numbers": ungrounded,
            "cited": sorted(cited), "method": "citation label validation + numeric grounding against retrieved passages"}


def chart_compute(data, question):
    """Deterministic arithmetic on values a vision model extracted from a chart."""
    if isinstance(data, str):
        m = re.search(r"\{.*\}", data, re.S)
        data = json.loads(m.group(0)) if m else {}
    items = data.get("items") or []
    pairs = [(str(i.get("label")), float(i.get("value"))) for i in items if isinstance(i, dict) and isinstance(i.get("value"), (int, float))]
    if len(pairs) < 2:
        raise ValueError("Vision output did not contain at least two labelled numeric values")
    unit = data.get("unit") or ""
    hi = max(pairs, key=lambda p: p[1])
    lo = min(pairs, key=lambda p: p[1])
    total = clean_number(sum(v for _, v in pairs))
    facts = {"highest": hi[0], "highest_value": clean_number(hi[1]), "lowest": lo[0], "lowest_value": clean_number(lo[1]),
             "total": total, "difference_highest_lowest": clean_number(hi[1] - lo[1]), "mean": clean_number(round(total / len(pairs), 6))}
    steps = ["Extracted values: " + ", ".join(f"{l}: {fmt(clean_number(v))}" for l, v in pairs),
             f"Highest: {hi[0]} ({fmt(clean_number(hi[1]))} {unit}); Lowest: {lo[0]} ({fmt(clean_number(lo[1]))} {unit})",
             f"Total: {fmt(total)} {unit}; Difference highest − lowest: {fmt(facts['difference_highest_lowest'])} {unit}"]
    return {"operation": "chart_compute", "value": total, "facts": facts, "pairs": pairs, "unit": unit, "steps": steps,
            "formatted": f"Highest {hi[0]}, lowest {lo[0]}, total {fmt(total)} {unit}".strip()}


def verify_chart(r):
    vals = [v for _, v in r["pairs"]]
    return {"passed": abs(sum(vals) - r["facts"]["total"]) < 1e-9 and max(vals) == r["facts"]["highest_value"],
            "method": "recompute aggregates from extracted values (values themselves come from a vision model and are not independently verified)"}

def audio_compute(data,question):
    """Arithmetic over a model transcript; never labels transcription independently verified."""
    from . import mathtools
    text=str(data.get('transcript',''))
    if not text.strip():raise ValueError('Audio extraction did not return a transcript')
    word=re.search(r"\b(?:word|occurrences of)\s+['\"]([\w-]+)['\"]",question,re.I)
    mult=re.search(r'\bmultiply (?:that count |it )?by\s+([0-9]+(?:\.[0-9]+)?)',question,re.I)
    if word:
        count=len(re.findall(r'(?<!\w)'+re.escape(word.group(1))+r'(?!\w)',text,re.I))
        expression=str(count)+(('*'+mult.group(1)) if mult else '')
    else:
        expression=data.get('expression')
        if not isinstance(expression,str):raise ValueError('No safe arithmetic expression could be extracted from the recording')
        # Prevent newly invented operands; operation meaning is still model-based.
        operands={float(x) for x in re.findall(r'(?<![\w.])[0-9]+(?:\.[0-9]+)?',expression)}
        source=set(mathtools.number_list(text+' '+question))
        if not operands.issubset(source):raise ValueError('Extracted expression contains numbers absent from transcript and question')
    result=mathtools.run('arithmetic',expression)
    result.update(operation='audio_calculation',transcript=text,expression=expression,markdown='### Transcript\n\n'+text+'\n\n### Calculation\n\n\\['+expression.replace('*',r'\times')+' = '+str(result['value'])+'\\]\n\nArithmetic checked independently. Audio transcription and operation interpretation are model-based and not independently verified.')
    return result

def verify_audio(result):
    from . import mathtools
    return {**mathtools.verify_arithmetic(result),'method':'Independent arithmetic recomputation over extracted transcript; speech recognition is not independently verified'}


def compare_numeric_fields(query,hits,ids):
    """Verbatim field comparison; no generated interpretation or invented citations."""
    names=set()
    for hit in hits:names.update(storage.query_terms(re.sub(r'[^a-zA-Z0-9]+',' ',hit['name'].rsplit('.',1)[0])))
    ignored=names|set(storage.query_terms('compare comparison differences both between period periods policy document documents cite'))
    terms=set(_query_content_terms(query))-ignored
    rows=[]
    for document_id in ids:
        choices=[]
        for hit in hits:
            if hit['document_id']!=document_id:continue
            for sentence in _sentences(hit['text']):
                overlap=terms&set(storage.query_terms(sentence))
                if _num_set(sentence) and overlap:choices.append((len(overlap),sentence,hit))
        if not choices:raise LookupError('No supporting quantitative passage found for every selected document')
        _,sentence,hit=max(choices,key=lambda value:value[0]);rows.append((hit['name'],sentence,hit['citation']))
    if len(rows)<2:raise LookupError('Select at least two documents for comparison')
    clean=lambda value:str(value).replace('|','\\|').replace('\n',' ')
    answer='| Document | Stated fact | Source |\n| --- | --- | --- |\n'+'\n'.join('| '+' | '.join(map(clean,row))+' |' for row in rows)
    return {'answer':answer,'found':True,'method':'Verbatim numeric-field comparison across selected documents; semantic interpretation not independently verified'}
