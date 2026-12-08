"""Deterministic mathematical handlers with typed inputs.

Every handler: parse(prompt) -> params (or raises MissingInfo / ParseError),
compute(params) -> result dict with value, steps, formula, and verify(result)
-> independent recomputation. No eval/exec: a whitelisted AST interpreter.
"""

import ast
import math
import operator
import re
import statistics
from fractions import Fraction

from .numparse import normalise, fmt, detect_currency, clean_number, NUM


class ParseError(ValueError):
    """Input could not be interpreted by this handler."""


class MissingInfo(ValueError):
    """Required information is genuinely absent; clarification is needed."""

    def __init__(self, message, missing):
        super().__init__(message)
        self.missing = missing


class MathDomainError(ValueError):
    """Well-formed but mathematically undefined (e.g. division by zero)."""


# ---------------------------------------------------------------- safe evaluator
BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}


def _deg_trig(fn, degrees):
    return (lambda x: fn(math.radians(x))) if degrees else fn


def _inv_trig(fn, degrees):
    return (lambda x: math.degrees(fn(x))) if degrees else fn


def _factorial(x):
    if x != int(x) or x < 0 or x > 170:
        raise MathDomainError("Factorial requires an integer from 0 to 170")
    return math.factorial(int(x))


def functions(degrees=False):
    return {
        "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
        "log": math.log10, "log10": math.log10, "log2": math.log2, "ln": math.log,
        "exp": math.exp, "abs": abs, "floor": math.floor, "ceil": math.ceil,
        "round": round, "factorial": _factorial,
        "sin": _deg_trig(math.sin, degrees), "cos": _deg_trig(math.cos, degrees),
        "tan": _deg_trig(math.tan, degrees), "asin": _inv_trig(math.asin, degrees),
        "acos": _inv_trig(math.acos, degrees), "atan": _inv_trig(math.atan, degrees),
    }


CONSTANTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression, variables=None, degrees=False, exact=False):
    """Evaluate arithmetic with a whitelisted AST. exact=True uses Fractions."""
    if len(expression) > 400:
        raise ParseError("Expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ParseError("Not a valid arithmetic expression") from None
    if sum(1 for _ in ast.walk(tree)) > 160:
        raise ParseError("Expression too complex")
    fns = functions(degrees)
    variables = variables or {}

    def run(n):
        if isinstance(n, ast.Expression):
            return run(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            v = n.value
            if exact:
                v = Fraction(str(v)) if isinstance(v, float) else Fraction(v)
        elif isinstance(n, ast.Name):
            if n.id in variables:
                v = variables[n.id]
            elif n.id in CONSTANTS:
                v = CONSTANTS[n.id]
                if exact:
                    raise ParseError("inexact")
            else:
                raise ParseError(f"Unknown name '{n.id}'")
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = run(n.operand)
            v = -v if isinstance(n.op, ast.USub) else v
        elif isinstance(n, ast.BinOp) and type(n.op) in BINOPS:
            a, b = run(n.left), run(n.right)
            if isinstance(n.op, (ast.Div, ast.Mod, ast.FloorDiv)) and b == 0:
                raise MathDomainError("Division by zero is undefined")
            if isinstance(n.op, ast.Pow):
                if abs(b) > 1000 or (abs(a) > 1 and abs(b) * math.log10(abs(float(a))) > 300):
                    raise MathDomainError("Power exceeds the safe numeric range")
                if exact and (b != int(b)):
                    raise ParseError("inexact")
                if a == 0 and b < 0:
                    raise MathDomainError("Zero cannot be raised to a negative power")
                if exact:
                    b = int(b)
            v = BINOPS[type(n.op)](a, b)
            if isinstance(v, complex):
                raise MathDomainError("Result is not a real number")
        elif (
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id in fns and len(n.args) == 1 and not n.keywords
        ):
            if exact:
                raise ParseError("inexact")
            arg = float(run(n.args[0]))
            try:
                v = fns[n.func.id](arg)
            except (ValueError, OverflowError):
                raise MathDomainError(f"{n.func.id}({clean_number(arg)}) is undefined over the real numbers") from None
        else:
            raise ParseError("Only numeric arithmetic and whitelisted functions are allowed")
        if not exact:
            if isinstance(v, complex) or not math.isfinite(float(v)) or abs(float(v)) > 1e300:
                raise MathDomainError("Result outside the safe numeric range")
        return v

    return run(tree)


# ---------------------------------------------------------------- arithmetic NL
LEADING = re.compile(
    r"^\s*(?:(?:please|plase)\s+help[,:]?\s*|(?:hey,?\s*)?(?:can|could|would)\s+(?:you|u)\s+(?:work\s+this\s+out|help(?:\s+me)?(?:\s+with\s+this)?)[?,:]?\s*|for\s+my\s+homework,?\s*|quick\s+question[:,]?\s*|i\s+need\s+this\s+for\s+my\s+notes[:,]?\s*)*"
    r"(?:please|plase)?\s*(?:can you\s+|could you\s+)?(?:calcl?u?l?[ua]*t\w*|calcluate|comput\w*|evaluat\w*|work out|"
    r"find(?: the value of)?|solve|what(?:'s| is)(?: the value of| the result of)?|"
    r"how much is|tell me|give me)\s*:?\s*",
    re.I,
)
VERBAL = [
    (r"\bsquare root of\b", " sqrt "), (r"\bcube root of\b", " cbrt "),
    (r"\bnatural log(?:arithm)? of\b", " ln "), (r"\blog(?:arithm)? (?:base 10 )?of\b", " log "),
    (r"\b(sine|sin) of\b", " sin "), (r"\b(cosine|cos) of\b", " cos "), (r"\b(tangent|tan) of\b", " tan "),
    (r"\bfactorial of\b", " factorial "),
    (r"\bto the power of\b", " ** "), (r"\braised to(?: the power of)?\b", " ** "),
    (r"\bmultiplied by\b", " * "), (r"\btimes\b", " * "), (r"\bdivided by\b", " / "),
    (r"\bover\b", " / "), (r"\bplus\b", " + "), (r"\bminus\b", " - "),
    (r"\bmod(?:ulo)?\b", " % "), (r"\bsquared\b", " ** 2 "), (r"\bcubed\b", " ** 3 "),
    (r"\bx\b(?=\s*\d)", " * "),
]
FN_NAMES = "sqrt|cbrt|ln|log10|log2|log|exp|sin|cos|tan|asin|acos|atan|abs|factorial|floor|ceil"
_CONTAINER_NOUNS = r"rows?|boxes?|packs?|crates?|cartons?|stacks?|sets?|bags?|bundles?|groups?|pallets?|trays?"


def _num_values(text):
    """Extract float representations of all numeric literals in normalised text."""
    s = normalise(text)
    s = re.sub(r"\bzero\b", "0", s, flags=re.I)
    vals = []
    for tok in re.findall(r"(?<![a-zA-Z_])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![a-zA-Z_])", s):
        try:
            vals.append(abs(float(tok)))
        except ValueError:
            pass
    return vals


def _operands_covered(source_prompt, expr):
    """True iff every numeric value in the original request appears in the evaluated expression."""
    src_vals = _num_values(re.sub(r"`([^`]+)`", r"\1", source_prompt))
    if not src_vals:
        return True
    expr_vals = _num_values(expr)
    remaining = list(expr_vals)
    for sv in src_vals:
        idx = next((i for i, ev in enumerate(remaining) if math.isclose(sv, ev, rel_tol=1e-9, abs_tol=1e-9)), None)
        if idx is None:
            return False
        remaining.pop(idx)
    return True


def _has_unsupported_word_math(prompt):
    """Detect word-problem features unsupported by single-scalar arithmetic (multi-output, ceiling, vague interest)."""
    low = normalise(prompt).lower()
    if re.search(r"\bfind\s+both\b|\bfind\b[^?.]{0,80}\band\s+(?:change|overall|each|difference|remainder|remaining|total)\b", low):
        return "Multiple requested outputs require structured planning"
    if re.search(r"\bhow many\s+(?:whole|full|complete)\b|\brounded up\b", low) and not re.search(r"\b(?:ceil|floor)\s*\(", low):
        return "Quantized/ceiling word problem requires structured planning"
    if re.search(r"\binterest\b", low) and not re.search(r"\b(?:simple|compound)\b", low):
        return "Interest type and parameters require clarification"
    return None


def arithmetic_expression(prompt):
    """Turn a natural-language arithmetic request into a safe expression string."""
    raw = prompt.strip()
    m = re.search(r"`([^`]+)`", raw)
    s = m.group(1) if m else raw
    if not m:
        unsupported = _has_unsupported_word_math(raw)
        if unsupported:
            raise ParseError(unsupported)
    s = normalise(s)
    s = re.sub(r"^(?:please|plase),?\s*(?:if you would be so kind,?\s*)?", "", s, flags=re.I)
    s = re.sub(r"\s+(?:thank you(?: very much)?|thanks(?: a lot)?)\s*[.!]*$", "", s, flags=re.I)
    s = LEADING.sub("", s)
    s = re.sub(r"^(?:for me\s+)?(?:the value of\s+)?", "", s, flags=re.I)
    s = re.sub(r"[?!]+\s*$", "", s).strip().rstrip(".").strip()
    low = s.lower()
    # Imperative verb forms.
    patterns = [
        (rf"^divide ({NUM}) by ({NUM})$", "({0})/({1})"),
        (rf"^multiply ({NUM}) (?:by|and|with) ({NUM})$", "({0})*({1})"),
        (rf"^add ({NUM}) (?:and|to) ({NUM})$", "({0})+({1})"),
        (rf"^subtract ({NUM}) from ({NUM})$", "({1})-({0})"),
        (rf"^(?:the )?sum of ({NUM}) and ({NUM})$", "({0})+({1})"),
        (rf"^(?:the )?product of ({NUM}) and ({NUM})$", "({0})*({1})"),
        (rf"^(?:the )?difference between ({NUM}) and ({NUM})$", "({0})-({1})"),
        (rf"^(?:the )?quotient of ({NUM}) (?:and|by) ({NUM})$", "({0})/({1})"),
    ]
    low = re.sub(r"\bzero\b", "0", low)
    rem_m = re.match(r"^(?:the\s+)?(?:exact\s+)?remainder\s+(?:when\s+|of\s+)?(.+?)\s+(?:is\s+)?divided\s+by\s+(.+)$", low)
    if rem_m:
        low = f"({rem_m.group(1).strip()}) % ({rem_m.group(2).strip()})"
    for pat, tpl in patterns:
        mm = re.match(pat, low)
        if mm:
            expr = tpl.format(*mm.groups())
            if _operands_covered(s, expr):
                return expr
    for pat, rep in VERBAL:
        low = re.sub(pat, rep, low)
    low = re.sub(r"\b(?:degrees?|deg|radians?|rad)\b|°", " ", low)
    low = re.sub(r"\b(?:the|of|by|is|equals?|=)\b", " ", low)
    low = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", low)
    low = re.sub(rf"\b({FN_NAMES})\s+(-?\d+(?:\.\d+)?|pi|e)\b", r"\1(\2)", low)
    low = re.sub(rf"\b({FN_NAMES})\s*\(", r"\1(", low)
    low = re.sub(r"(\d)\s*\(", r"\1*(", low)
    low = re.sub(r"\)\s*(\d)", r")*\1", low)
    low = re.sub(r"\s+", " ", low).strip()
    allowed = re.fullmatch(rf"(?:[\d.\s+\-*/()%eE]|{FN_NAMES}|pi)+", low)
    if not allowed and low:
        # Filler words around an expression ('yo whats 17 times 23'): take the longest math span only if
        # no other numbers from the prompt are dropped outside the selected span.
        spans = re.findall(rf"(?:[\d.\s+\-*/()%]|\b(?:{FN_NAMES})\b|\bpi\b)+", low)
        spans = [x.strip() for x in spans if re.search(rf"\d\s*(?:\*\*|[+\-*/%])\s*[\d(]|\b(?:{FN_NAMES})\(", x)]
        words = re.findall(r"[a-z]{2,}", re.sub(rf"\b(?:{FN_NAMES}|pi)\b", "", low))
        computational = re.search(r"\b(?:calcl?ulat\w*|comput\w*|what(?:'s|\s+is|\s+are)|how much|evaluat\w*|result|answer|value)\b", raw, re.I) or len(words) <= 3
        if spans and computational and len(words) <= 9:
            candidate = max(spans, key=len)
            if _operands_covered(s, candidate):
                low = candidate
                allowed = True
    if not low or not allowed or not re.search(r"\d|pi", low) or not _operands_covered(s, low):
        return inventory_balance_expression(prompt)
    if not re.search(rf"[+\-*/%]|{FN_NAMES}|\*\*", low):
        return inventory_balance_expression(prompt)
    return low


def inventory_balance_expression(prompt):
    """Parse unambiguous sequential inventory/balance conservation word problems into an arithmetic expression."""
    unsupported = _has_unsupported_word_math(prompt)
    if unsupported:
        raise ParseError(unsupported)
    raw = normalise(prompt).strip()
    low = raw.lower()
    if re.search(r"\b(each|per|every|daily|hourly|weekly|monthly|yearly|annual|percent|%|interest|gst|tax|discount|median|mean|average)\b", low):
        raise ParseError("Not a single-step sequential balance problem")
    if not re.search(r"\b(remain|left|balance|now|total|how many|how much)\b", low):
        raise ParseError("No balance/remaining question")
    mul_start_m = re.search(
        rf"\b(?:opens?|starts?|begins?|started|opened|began|has|have|had)\s+(?:with\s+)?({NUM})\s+(?:{_CONTAINER_NOUNS})\s+(?:of|with|containing)\s+({NUM})\b",
        low,
    )
    if mul_start_m:
        start_expr = f"({mul_start_m.group(1)} * {mul_start_m.group(2)})"
        rest = low[mul_start_m.end():]
    else:
        start_m = re.search(rf"\b(?:opens?|starts?|begins?|started|opened|began|has|have|had)\s+(?:with\s+)?(?:[₹$€£]|inr|usd|rs\.?)?\s*({NUM})\b", low)
        if not start_m:
            raise ParseError("No starting quantity found")
        start_expr = start_m.group(1)
        rest = low[start_m.end():]
    op_pat = re.compile(rf"\b(sells?|sold|spends?|spent|ships?|shipped|removes?|removed|loses?|lost|uses?|used|gives?\s+away|sends?\s+away|deducts?|deducted|receives?|received|adds?|added|gets?|got|buys?|bought|gains?|gained|deposits?|deposited|restocks?|restocked)\b[^0-9]*?(?:[₹$€£]|inr|usd|rs\.?)?\s*({NUM})\b")
    ops = list(op_pat.finditer(rest))
    if not ops:
        raise ParseError("No transaction steps found")
    sub_words = ("sell", "sold", "spend", "spent", "ship", "remove", "lose", "lost", "use", "give", "send", "deduct")
    parts = [start_expr]
    for m in ops:
        verb, qty = m.group(1), m.group(2)
        sign = "-" if any(verb.startswith(w) for w in sub_words) else "+"
        parts.append(f"{sign} {qty}")
    expr = " ".join(parts)
    if not _operands_covered(raw, expr):
        raise ParseError("Expression omitted numeric operands present in prompt")
    return expr


def arithmetic(prompt):
    expr = arithmetic_expression(prompt)
    degrees = bool(re.search(r"degree|°|\bdeg\b", prompt, re.I))
    value = safe_eval(expr, degrees=degrees)
    scientific = bool(re.search(FN_NAMES + "|pi", expr))
    steps = [f"Interpreted expression: {expr}"]
    if scientific and re.search(r"sin|cos|tan", expr):
        steps.append("Trigonometric arguments in " + ("degrees" if degrees else "radians"))
    value = clean_number(float(value) if not isinstance(value, int) else value)
    return {
        "operation": "scientific" if scientific else "arithmetic",
        "expression": expr, "degrees": degrees, "value": value,
        "source_prompt": prompt, "source_numbers": _num_values(re.sub(r"`([^`]+)`", r"\1", prompt)),
        "formatted": fmt(value, 6 if isinstance(value, float) else 0),
        "steps": steps + [f"Result: {fmt(value, 6 if isinstance(value, float) else 0)}"],
        "formula": expr,
    }


def verify_arithmetic(result):
    """Independent check: rational/float re-evaluation PLUS request operand/representation faithfulness."""
    expr = result["expression"]
    src_prompt = result.get("source_prompt")
    if src_prompt:
        if _has_unsupported_word_math(src_prompt):
            return {"passed": False, "method": "request representation faithfulness check failed (unsupported multi-output/quantized structure)"}
        if not _operands_covered(src_prompt, expr):
            return {"passed": False, "method": "request representation faithfulness check failed (numeric operands dropped from expression)"}
    elif result.get("source_numbers"):
        expr_vals = _num_values(expr)
        rem = list(expr_vals)
        for sv in result["source_numbers"]:
            idx = next((i for i, ev in enumerate(rem) if math.isclose(sv, ev, rel_tol=1e-9, abs_tol=1e-9)), None)
            if idx is None:
                return {"passed": False, "method": "request representation faithfulness check failed (missing source operands)"}
            rem.pop(idx)
    try:
        exact = safe_eval(expr, exact=True)
        ok = math.isclose(float(exact), float(result["value"]), rel_tol=1e-9, abs_tol=1e-9)
        return {"passed": ok, "method": "exact rational re-evaluation with request operand faithfulness"}
    except (ParseError, MathDomainError):
        again = safe_eval(expr, degrees=result.get("degrees", False))
        ok = math.isclose(float(again), float(result["value"]), rel_tol=1e-12, abs_tol=1e-12)
        return {"passed": ok, "method": "independent float re-evaluation (transcendental functions) with request operand faithfulness"}


# ---------------------------------------------------------------- percentages
def percentage(prompt):
    s = normalise(prompt).lower()
    m = re.search(rf"({NUM})\s*(?:%|percent|per cent|pc)\s*of\s*(?:[₹$€£]\s*)?({NUM})", s)
    if m:
        p, base = float(m[1]), float(m[2])
        v = clean_number(p / 100 * base)
        return {"operation": "percentage_of", "value": v, "params": {"percent": p, "base": base},
                "formula": "value = percent / 100 × base",
                "steps": [f"{clean_number(p)}% of {fmt(clean_number(base),2)} = {clean_number(p)}/100 × {fmt(clean_number(base),2)} = {fmt(v, 4)}"],
                "formatted": fmt(v, 4)}
    m = re.search(rf"what (?:percent|percentage|%) (?:of ({NUM}) is ({NUM})|is ({NUM}) of ({NUM}))", s)
    if m:
        if m[1]:
            base, part = float(m[1]), float(m[2])
        else:
            part, base = float(m[3]), float(m[4])
        if base == 0:
            raise MathDomainError("Percentage of zero is undefined")
        v = clean_number(part / base * 100)
        return {"operation": "percentage_ratio", "value": v, "params": {"part": part, "base": base},
                "formula": "percent = part / base × 100",
                "steps": [f"{clean_number(part)} / {clean_number(base)} × 100 = {fmt(v,4)}%"], "formatted": fmt(v, 4) + "%"}
    raise ParseError("No percentage pattern")


def verify_percentage(r):
    p = r["params"]
    if r["operation"] == "percentage_of":
        v = Fraction(str(p["percent"])) * Fraction(str(p["base"])) / 100
    else:
        v = Fraction(str(p["part"])) / Fraction(str(p["base"])) * 100
    return {"passed": math.isclose(float(v), float(r["value"]), rel_tol=1e-9), "method": "exact rational recomputation"}


# ---------------------------------------------------------------- finance
FREQ = [
    (r"\b(daily|every day|per day)\b", 365, "daily"),
    (r"\b(weekly)\b", 52, "weekly"),
    (r"\b(monthly|every month|per month)\b", 12, "monthly"),
    (r"\b(quarterly|every quarter|per quarter)\b", 4, "quarterly"),
    (r"\b(semi-?annually|half-?yearly|semi-?annual|twice a year|every six months)\b", 2, "semiannually"),
    (r"\b(annually|yearly|per annum|every year|annual(?:ly)? compounded|p\.?a\.?)\b", 1, "annually"),
]


def _money(s):
    """Principal: currency-marked number, else number after principal/on/of/invest."""
    m = re.search(rf"(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)\s*({NUM})", s)
    if m:
        return float(m[1])
    m = re.search(rf"({NUM})\s*(?:rupees|dollars|euros|pounds|inr|usd)\b", s)
    if m:
        return float(m[1])
    m = re.search(rf"(?:principal(?: amount)?(?: of)?|invest(?:ed|ment of|ing)?|deposit(?:ed| of)?|"
                  rf"loan of|borrow(?:ed)?|sum of|amount of|on)\s*(?:is\s*|=\s*)?({NUM})(?!\s*(?:%|percent|years?|yrs?|months?))", s)
    if m:
        return float(m[1])
    m = re.search(rf"\b(?:for|of)\s+({NUM})(?!\s*(?:%|percent|years?|yrs?|months?|quarters?|days?))", s)
    if m:
        return float(m[1])
    return None


def _rate(s):
    m = re.search(rf"({NUM})\s*(?:%|percent|per cent|pc)", s)
    if m:
        return float(m[1]), "percent"
    m = re.search(rf"(?:rate(?: of interest)?|interest rate|annual rate)\s*(?:of|is|=|at)?\s*({NUM})(?!\s*(?:years?|months?))", s)
    if m:
        v = float(m[1])
        return (v, "decimal") if v < 1 else (v, "percent")
    return None, None


def _years(s):
    m = re.search(rf"({NUM})\s*(?:years?|yrs?|yr)\b", s)
    if m:
        return float(m[1]), f"{clean_number(float(m[1]))} years"
    m = re.search(rf"({NUM})\s*months?\b", s)
    if m:
        return float(m[1]) / 12, f"{clean_number(float(m[1]))} months"
    m = re.search(rf"({NUM})\s*quarters?\b", s)
    if m:
        return float(m[1]) / 4, f"{clean_number(float(m[1]))} quarters"
    m = re.search(rf"({NUM})\s*days?\b", s)
    if m:
        return float(m[1]) / 365, f"{clean_number(float(m[1]))} days"
    return None, None


def interest_params(prompt, need_frequency=True):
    s = normalise(prompt).lower()
    currency = detect_currency(prompt)
    principal = _money(s)
    rate, rate_kind = _rate(s)
    years, duration_text = _years(s)
    assumptions = []
    missing = [k for k, v in (("principal", principal), ("annual interest rate", rate), ("duration", years)) if v is None]
    if missing:
        raise MissingInfo("Missing " + ", ".join(missing) + " for the interest calculation", missing)
    r = rate / 100 if rate_kind == "percent" else rate
    if rate_kind == "decimal":
        assumptions.append(f"Rate {rate} interpreted as a decimal fraction ({clean_number(rate*100)}%)")
    n, freq = 1, "annually"
    if need_frequency:
        hit = next(((k, name) for pat, k, name in FREQ if re.search(pat, s)), None)
        if hit:
            n, freq = hit
        else:
            assumptions.append("Compounding frequency not stated; annual compounding assumed")
    if principal < 0 or not 0 <= r <= 1 or not 0 < years <= 100:
        raise ParseError("Interest parameters outside supported range (rate 0–100%, duration ≤100 years)")
    return {"principal": principal, "rate": r, "rate_percent": clean_number(r * 100), "years": years,
            "duration_text": duration_text, "n": n, "frequency": freq, "currency": currency,
            "assumptions": assumptions}


def compound_interest(prompt):
    p = interest_params(prompt)
    P, r, t, n, cur = p["principal"], p["rate"], p["years"], p["n"], p["currency"]
    amount = P * (1 + r / n) ** (n * t)
    ci = amount - P
    amount, ci = round(amount, 2), round(ci, 2)
    f = lambda v: fmt(v, 2, cur)
    return {
        "operation": "compound_interest", "params": p, "value": ci, "amount": amount,
        "formula": "A = P × (1 + r/n)^(n·t); CI = A − P",
        "steps": [
            f"Principal P = {f(P)}", f"Annual rate r = {p['rate_percent']}% = {clean_number(r)}",
            f"Duration t = {p['duration_text']} ({clean_number(round(t,6))} years)",
            f"Compounding n = {n} per year ({p['frequency']})",
            f"A = {f(P)} × (1 + {clean_number(r)}/{n})^({n}×{clean_number(round(t,6))}) = {f(amount)}",
            f"CI = A − P = {f(amount)} − {f(P)} = {f(ci)}",
        ] + p["assumptions"],
        "formatted": f(ci), "summary": {"Final amount": f(amount), "Compound interest": f(ci)},
    }


def verify_compound(r):
    """Independent iterative compounding, period by period."""
    p = r["params"]
    periods = p["n"] * p["years"]
    whole = int(periods)
    bal = p["principal"]
    for _ in range(whole):
        bal += bal * p["rate"] / p["n"]
    frac = periods - whole
    if frac:
        bal *= (1 + p["rate"] / p["n"]) ** frac
    ok = abs(round(bal, 2) - r["amount"]) <= 0.011
    return {"passed": ok, "method": f"iterative compounding over {clean_number(round(periods,6))} periods",
            "recomputed_amount": round(bal, 2)}


def simple_interest(prompt):
    p = interest_params(prompt, need_frequency=False)
    P, r, t, cur = p["principal"], p["rate"], p["years"], p["currency"]
    si = round(P * r * t, 2)
    f = lambda v: fmt(v, 2, cur)
    return {"operation": "simple_interest", "params": p, "value": si, "amount": round(P + si, 2),
            "formula": "SI = P × r × t", "formatted": f(si),
            "steps": [f"SI = {f(P)} × {clean_number(r)} × {clean_number(round(t,6))} = {f(si)}",
                      f"Total amount = {f(round(P + si, 2))}"] + p["assumptions"],
            "summary": {"Simple interest": f(si), "Total amount": f(round(P + si, 2))}}


def verify_simple(r):
    p = r["params"]
    v = Fraction(str(p["principal"])) * Fraction(str(p["rate"])) * Fraction(str(p["years"]))
    return {"passed": abs(float(v) - r["value"]) <= 0.011, "method": "exact rational recomputation"}


def loan_emi(prompt):
    p = interest_params(prompt, need_frequency=False)
    P, t, cur = p["principal"], p["years"], p["currency"]
    i = p["rate"] / 12
    n = round(t * 12)
    emi = P / n if i == 0 else P * i * (1 + i) ** n / ((1 + i) ** n - 1)
    emi = round(emi, 2)
    f = lambda v: fmt(v, 2, cur)
    return {"operation": "loan_emi", "params": {**p, "months": n}, "value": emi, "formatted": f(emi),
            "formula": "EMI = P·i·(1+i)^n / ((1+i)^n − 1), i = annual rate / 12",
            "steps": [f"Monthly rate i = {clean_number(p['rate'])}/12", f"Months n = {n}", f"EMI = {f(emi)}",
                      f"Total repayment = {f(round(emi * n, 2))}", f"Total interest = {f(round(emi * n - P, 2))}"],
            "summary": {"Monthly EMI": f(emi), "Total repayment": f(round(emi * n, 2))}}


def verify_emi(r):
    p = r["params"]
    bal, i = p["principal"], p["rate"] / 12
    for _ in range(p["months"]):
        bal = bal * (1 + i) - r["value"]
    return {"passed": abs(bal) <= max(1.0, p["principal"] * 1e-4), "method": "amortisation schedule ends at zero balance",
            "residual": round(bal, 2)}


def discount(prompt):
    s = normalise(prompt).lower()
    cur = detect_currency(prompt)
    rate, _ = _rate(s)
    price = _money(s)
    if price is None:
        nums = [float(x) for x in re.findall(NUM, re.sub(rf"{NUM}\s*(?:%|percent)", "", s))]
        price = nums[0] if nums else None
    if rate is None or price is None:
        raise MissingInfo("Discount needs a price and a percentage", [k for k, v in (("price", price), ("discount rate", rate)) if v is None])
    off = round(price * rate / 100, 2)
    final = round(price - off, 2)
    f = lambda v: fmt(v, 2, cur)
    return {"operation": "discount", "params": {"price": price, "rate": rate}, "value": final, "formatted": f(final),
            "formula": "final = price × (1 − d/100)",
            "steps": [f"Discount = {f(price)} × {clean_number(rate)}% = {f(off)}", f"Final price = {f(price)} − {f(off)} = {f(final)}"],
            "summary": {"Discount": f(off), "Final price": f(final)}}


def verify_discount(r):
    p = r["params"]
    v = Fraction(str(p["price"])) * (1 - Fraction(str(p["rate"])) / 100)
    return {"passed": abs(float(v) - r["value"]) <= 0.011, "method": "exact rational recomputation"}


def sales_tax(prompt):
    text = normalise(prompt).lower()
    rate, _ = _rate(text)
    price = _money(text)
    if rate is None or price is None:
        raise MissingInfo("Tax calculation needs a base price and tax percentage", ["base price and tax percentage"])
    if re.search(r"inclusive|included|including", text):
        raise ParseError("Tax-inclusive price requires a different calculation; provide an explicit base price plus tax")
    value = round(price * (1 + rate / 100), 2)
    return {"operation":"sales_tax", "params":{"price":price,"rate":rate},"value":value,
            "formatted":fmt(value,2,detect_currency(prompt)), "formula":"total = base price × (1 + tax/100)",
            "steps":[f"Base price {price}; tax {rate}%; total {value}"]}

def verify_sales_tax(result):
    p=result['params'];expected=Fraction(str(p['price']))*(1+Fraction(str(p['rate']))/100)
    return {'passed':abs(float(expected)-result['value'])<=.011,'method':'Independent rational tax recomputation'}


def percent_change(prompt):
    s = normalise(prompt).lower()
    m = re.search(rf"from\s*(?:[₹$€£]\s*)?({NUM})\s*to\s*(?:[₹$€£]\s*)?({NUM})", s)
    if not m:
        raise ParseError("Percentage change needs 'from A to B'")
    a, b = float(m[1]), float(m[2])
    if a == 0:
        raise MathDomainError("Percentage change from zero is undefined")
    v = clean_number(round((b - a) / a * 100, 6))
    word = "increase" if v >= 0 else "decrease"
    return {"operation": "percent_change", "params": {"from": a, "to": b}, "value": v,
            "formatted": f"{fmt(abs(v), 4)}% {word}", "formula": "change% = (new − old) / old × 100",
            "steps": [f"({clean_number(b)} − {clean_number(a)}) / {clean_number(a)} × 100 = {fmt(v,4)}%"]}


def verify_percent_change(r):
    p = r["params"]
    v = (Fraction(str(p["to"])) - Fraction(str(p["from"]))) / Fraction(str(p["from"])) * 100
    return {"passed": abs(float(v) - r["value"]) < 1e-6, "method": "exact rational recomputation"}


def profit_loss(prompt):
    s = normalise(prompt).lower()
    cur = detect_currency(prompt)
    cp = re.search(rf"(?:cost price|cp|bought(?: it)? (?:for|at)|purchased (?:for|at))\s*(?:of|is|=|:)?\s*(?:[₹$€£]|rs\.?|inr|usd|eur|gbp)?\s*({NUM})", s)
    sp = re.search(rf"(?:selling price|sp|sold(?: it)? (?:for|at))\s*(?:of|is|=|:)?\s*(?:[₹$€£]|rs\.?|inr|usd|eur|gbp)?\s*({NUM})", s)
    if not cp or not sp:
        raise MissingInfo("Profit/loss needs cost price and selling price", [k for k, v in (("cost price", cp), ("selling price", sp)) if not v])
    c, v_ = float(cp[1]), float(sp[1])
    if c == 0:
        raise MathDomainError("Cost price of zero makes the percentage undefined")
    diff = round(v_ - c, 2)
    pct = clean_number(round(diff / c * 100, 4))
    kind = "profit" if diff >= 0 else "loss"
    f = lambda x: fmt(x, 2, cur)
    return {"operation": "profit_loss", "params": {"cost": c, "sell": v_, "percentage_requested": bool(re.search(r"percent|%",s))}, "value": abs(pct) if re.search(r"percent|%",s) else abs(diff),
            "formatted": (f"{fmt(abs(pct),2)}% {kind} ({f(abs(diff))})" if re.search(r"percent|%",s) else f"{kind} of {f(abs(diff))} ({fmt(abs(pct),2)}%)"), "formula": "P/L = SP − CP; % = P/L ÷ CP × 100",
            "steps": [f"SP − CP = {f(v_)} − {f(c)} = {f(diff)}", f"{kind.title()} % = {f(abs(diff))} / {f(c)} × 100 = {fmt(abs(pct),2)}%"],
            "summary": {kind.title(): f(abs(diff)), kind.title() + " %": fmt(abs(pct), 2) + "%"}}


def verify_profit_loss(r):
    p = r["params"]
    expected=abs(p["sell"]-p["cost"])/(p["cost"]/100) if p.get("percentage_requested") else abs(p["sell"]-p["cost"])
    return {"passed": abs(expected-r["value"]) <= 0.011, "method": "independent difference and percentage recomputation"}


# ---------------------------------------------------------------- statistics
STAT_WORDS = {
    "sum": "sum", "total": "sum", "mean": "mean", "average": "mean", "avg": "mean",
    "median": "median", "mode": "mode", "minimum": "min", "min": "min", "smallest": "min", "lowest": "min",
    "maximum": "max", "max": "max", "largest": "max", "highest": "max", "range": "range",
    "variance": "variance", "standard deviation": "stdev", "std dev": "stdev", "stdev": "stdev", "sd": "stdev",
}


def number_list(text):
    # Explicit brackets make commas list separators, never digit grouping.
    bracket = re.search(r"\[([^\[\]]+)\]", text)
    if bracket:
        parts = re.split(r"[,;]", bracket[1])
        if len(parts) > 1:
            try:
                return [float(normalise(part.strip())) for part in parts]
            except ValueError:
                return []
    # Spaced commas and semicolons also unambiguously separate values.
    text = re.sub(r",\s+|;", " ; ", text)
    s = normalise(text)
    m = re.search(rf"((?:{NUM})(?:\s*(?:,|;|\band\b|\s)\s*(?:{NUM}))+)", s)
    if not m:
        return []
    return [float(x) for x in re.findall(NUM, m.group(1))]


def stats(prompt):
    low = prompt.lower()
    ops = []
    for word, op in sorted(STAT_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + re.escape(word) + r"\b", low) and op not in ops:
            ops.append(op)
            low = re.sub(r"\b" + re.escape(word) + r"\b", " ", low)
    values = number_list(prompt)
    if not ops:
        raise ParseError("No statistic requested")
    if len(values) < 2:
        raise MissingInfo("Provide at least two numbers for the statistic", ["data values"])
    population = bool(re.search(r"\bpopulation\b", prompt, re.I))
    out, steps = {}, [f"Data (n={len(values)}): {', '.join(fmt(clean_number(v), 6) for v in values)}"]
    for op in ops:
        if op == "sum":
            out["sum"] = clean_number(math.fsum(values))
        elif op == "mean":
            out["mean"] = clean_number(statistics.fmean(values))
        elif op == "median":
            out["median"] = clean_number(statistics.median(values))
        elif op == "mode":
            modes = statistics.multimode(values)
            out["mode"] = [clean_number(m) for m in modes] if len(modes) < len(values) else "no repeated value"
        elif op == "min":
            out["min"] = clean_number(min(values))
        elif op == "max":
            out["max"] = clean_number(max(values))
        elif op == "range":
            out["range"] = clean_number(max(values) - min(values))
        elif op in ("variance", "stdev"):
            fn_p = statistics.pvariance if op == "variance" else statistics.pstdev
            fn_s = statistics.variance if op == "variance" else statistics.stdev
            out[op + ("_population" if population else "_sample")] = clean_number(round((fn_p if population else fn_s)(values), 10))
            out[op + ("_sample" if population else "_population")] = clean_number(round((fn_s if population else fn_p)(values), 10))
            steps.append(f"{op}: {'population (divide by n)' if population else 'sample (divide by n−1); population value also reported'}")
    primary_key = next(iter(out))
    return {"operation": "statistics", "params": {"values": values, "ops": ops, "population": population},
            "value": out[primary_key] if not isinstance(out[primary_key], (list, str)) else None,
            "results": out, "formatted": "; ".join(f"{k.replace('_', ' ')} = {v if isinstance(v,(list,str)) else fmt(v, 6)}" for k, v in out.items()),
            "formula": "standard library statistics (fsum, fmean, median, stdev/pstdev)", "steps": steps}


def verify_stats(r):
    vals = [Fraction(str(v)) for v in r["params"]["values"]]
    ok = True
    res = r["results"]
    if "sum" in res:
        ok &= abs(float(sum(vals)) - res["sum"]) < 1e-9
    if "mean" in res:
        ok &= abs(float(sum(vals) / len(vals)) - res["mean"]) < 1e-9
    for key in ("variance_sample", "variance_population", "stdev_sample", "stdev_population"):
        if key in res:
            mean = sum(vals) / len(vals)
            ss = sum((v - mean) ** 2 for v in vals)
            var = ss / (len(vals) - (1 if "sample" in key else 0))
            target = float(var) if key.startswith("variance") else math.sqrt(float(var))
            ok &= math.isclose(target, res[key], rel_tol=1e-8, abs_tol=1e-9)
    return {"passed": bool(ok), "method": "exact rational recomputation of moments"}


# ---------------------------------------------------------------- algebra
def algebra(prompt):
    s = normalise(prompt)
    if s.count("=") != 1:
        raise ParseError("No single equation found")
    toks = re.findall(r"\d+(?:\.\d+)?|[A-Za-z]+|\*\*|[+\-*/^()=]", s)
    i = toks.index("=")
    ok = lambda t: re.fullmatch(r"\d+(?:\.\d+)?|[A-Za-z]|\*\*|[+\-*/^()]", t) is not None
    lo, hi = i, i
    while lo > 0 and ok(toks[lo - 1]):
        lo -= 1
    while hi < len(toks) - 1 and ok(toks[hi + 1]):
        hi += 1
    eq = " ".join(toks[lo:hi + 1])
    if eq.startswith("=") or eq.endswith("="):
        raise ParseError("Incomplete equation")
    variables = sorted(set(re.findall(r"(?<![a-zA-Z])([a-zA-Z])(?![a-zA-Z])", eq)) - {"e"})
    if len(variables) != 1:
        raise ParseError("Only single-variable equations are supported")
    v = variables[0]
    lhs, rhs = eq.split("=", 1)

    def prep(side):
        side = side.replace("^", "**").strip()
        side = re.sub(rf"(\d)\s*({v})", r"\1*\2", side)
        side = re.sub(rf"({v}|\))\s*(\d|\()", r"\1*\2", side)
        side = re.sub(rf"(\d|\))\s*\(", r"\1*(", side)
        return side

    expr = f"({prep(lhs)})-({prep(rhs)})"
    f = lambda x: safe_eval(expr, {v: x})
    f0, f1, fm1, f2 = f(0), f(1), f(-1), f(2)
    a = (f1 + fm1 - 2 * f0) / 2
    b = (f1 - fm1) / 2
    c = f0
    if not math.isclose(a * 4 + b * 2 + c, f2, abs_tol=1e-9):
        raise ParseError("Only linear and quadratic equations are supported")
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            raise MathDomainError("Equation has no unique solution")
        roots = [clean_number(-c / b)]
        kind = "linear"
    else:
        d = b * b - 4 * a * c
        if d < 0:
            raise MathDomainError("No real solutions (negative discriminant)")
        roots = sorted({clean_number((-b + math.sqrt(d)) / (2 * a)), clean_number((-b - math.sqrt(d)) / (2 * a))})
        kind = "quadratic"
    return {"operation": "algebra", "params": {"equation": eq.strip(), "variable": v, "expression": expr},
            "value": roots[0] if len(roots) == 1 else None, "roots": roots,
            "formatted": ", ".join(f"{v} = {fmt(r, 6)}" for r in roots), "formula": f"{kind} equation in {v}",
            "steps": [f"Rearranged: {expr} = 0", f"Coefficients a={clean_number(a)}, b={clean_number(b)}, c={clean_number(c)}"]
            + [f"Solution: {v} = {fmt(r, 6)}" for r in roots]}


def verify_algebra(r):
    p = r["params"]
    ok = all(abs(safe_eval(p["expression"], {p["variable"]: x})) < 1e-6 for x in r["roots"])
    return {"passed": ok, "method": "substitute each root back into the equation"}


# ---------------------------------------------------------------- binomial probability
def binomial_probability(prompt):
    """Explicit independent, equal-probability Bernoulli events only; no guessing."""
    text = normalise(prompt).lower()
    if not re.search(r'\b(independent|binomial)\b', text) or re.search(r'not(?:\s+\w+){0,3}\s+independent|dependent trials|correlated|without replacement|unequal|different probabilities|except', text):
        raise ParseError('Binomial computation requires independent trials with a common event probability')
    event = re.search(r'\b(at least|at most|exactly|more than|fewer than|less than)\s+(\d+)\b', text)
    if event and re.match(r'\.\d', text[event.end():]):
        raise ParseError('Event count must be an integer')
    if not event:
        raise ParseError('Specify exactly, at least, at most, more than or fewer than a count')
    if len(re.findall(r'\b(?:at least|at most|exactly|more than|fewer than|less than)\s+\d+\b', text)) != 1:
        raise ParseError('Request a single binomial event per calculation')
    nmatch = (re.search(r'\bn\s*=\s*(\d+)\b', text) or
              re.search(r'\bout of\s+(\d+)\b', text) or
              re.search(r'\b(\d+)\s+(?:mutually\s+)?independent\s+\w+', text) or
              re.search(r'\b(\d+)\s+(?:trials|servers|components|devices|coins|tosses|flips|tests|attempts|items)\b', text))
    percentages = re.findall(r'(?<![\w.])(-?\d+(?:\.\d+)?)\s*(?:%|percent)', text)
    pvalues = re.findall(r'\bp\s*=\s*(0(?:\.\d+)?|1(?:\.0+)?)(?![\d.])\b', text)
    if not nmatch or len(set(percentages)) > 1 or (not percentages and len(pvalues) != 1):
        raise ParseError('Specify a trial count and one common event probability')
    raw_p = percentages[0] if percentages else pvalues[0]
    if len(raw_p) > 18:
        raise ParseError('Probability precision exceeds the supported limit')
    n, k = int(nmatch.group(1)), int(event.group(2))
    p = Fraction(raw_p) / (100 if percentages else 1)
    if not 1 <= n <= 200 or not 0 <= k <= n or not 0 <= p <= 1:
        raise MathDomainError('Binomial input requires 1–200 trials, a count from 0 to n, and probability from 0 to 1')
    # Reject a failure/success mismatch unless it can be unambiguously complemented.
    after = text[event.end():].split('.')[0].split('?')[0]
    failure_event = bool(re.search(r'\bfail(?:ure|ures|s)?\b', after[:55]))
    success_event = bool(re.search(r'\bsucceed|\bsuccess(?:es)?\b', after[:55]))
    failure_rate = bool(re.search(r'(?:%|percent)\s*(?:(?:probability|chance|risk)\s+of\s+)?fail(?:ure|ures|ing)?\b|failure\s+(?:probability|rate)\s*(?:of|is|=|:)?\s*\d', text))
    success_rate = bool(re.search(r'(?:%|percent)\s*(?:(?:probability|chance)\s+of\s+)?success(?:es)?\b|success\s+(?:probability|rate)\s*(?:of|is|=|:)?\s*\d', text))
    if success_event and failure_rate and not success_rate:
        p = 1 - p
    elif failure_event and success_rate and not failure_rate:
        p = 1 - p
    relation = event.group(1)
    lower, upper, symbol = {
        'at least': (k, n, r'\ge'), 'at most': (0, k, r'\le'),
        'exactly': (k, k, '='), 'more than': (k + 1, n, '>'),
        'fewer than': (0, k - 1, '<'), 'less than': (0, k - 1, '<'),
    }[relation]
    terms = [(j, Fraction(math.comb(n, j)) * p**j * (1-p)**(n-j)) for j in range(lower, upper + 1)]
    probability = sum((term for _, term in terms), Fraction(0))
    if probability and not float(probability):
        raise MathDomainError('Probability is below the supported floating-point reporting range')
    def probability_text(value):
        number = float(value)
        return f"{number:.12g}" if number and abs(number) < 1e-8 else fmt(number, 12)
    pnum, qnum = probability_text(p), probability_text(1-p)
    formula = r'\[P(X=j)=\binom{n}{j}p^j(1-p)^{n-j}\]'
    lines = [f'### Given\n\nTrials: {n}\n\nEvent probability: {pnum}\n\nOther outcome probability: {qnum}',
             '### Formula\n\n' + formula, '### Calculation']
    if len(terms) <= 12:
        for j, term in terms:
            lines.append(rf'\[P(X={j})=\binom{{{n}}}{{{j}}}({pnum})^{{{j}}}({qnum})^{{{n-j}}}={probability_text(term)}\]')
    lines.append(rf'\[P(X{symbol}{k})=\sum_{{j={lower}}}^{{{upper}}}\binom{{{n}}}{{j}}({pnum})^j({qnum})^{{{n}-j}}={probability_text(probability)}\]')
    percent = probability_text(probability * 100)
    lines.append(f'**Final answer:** {percent}%')
    return {'operation': 'binomial_probability', 'params': {'n': n, 'k': k, 'p': str(p), 'lower': lower, 'upper': upper},
            'value': float(probability), 'exact_probability': str(probability), 'formatted': percent + '%',
            'formula': formula, 'markdown': '\n\n'.join(lines),
            'steps': ['Binomial sum computed using exact rational arithmetic.']}


def verify_binomial(result):
    """Independent DP distribution via repeated Bernoulli convolution; no combinations."""
    params = result['params']
    p = Fraction(params['p'])
    distribution = [Fraction(1)]
    for _ in range(params['n']):
        next_row = [Fraction(0)] * (len(distribution) + 1)
        for j, value in enumerate(distribution):
            next_row[j] += value * (1-p)
            next_row[j+1] += value * p
        distribution = next_row
    expected = sum(distribution[params['lower']:params['upper']+1], Fraction(0)) if params['lower'] <= params['upper'] else Fraction(0)
    return {'passed': expected == Fraction(result['exact_probability']) and math.isclose(float(expected), result['value'], rel_tol=1e-12, abs_tol=1e-15),
            'method': 'Independent exact-rational Bernoulli convolution checked against the binomial sum'}


from . import symbolic, local_operations

HANDLERS = {
    "code_output": (local_operations.code_output, local_operations.verify_code_output),
    "date_time": (local_operations.calendar, local_operations.verify_calendar),
    "text_processing": (local_operations.text, local_operations.verify_text),
    "symbolic": (symbolic.compute, symbolic.verify),
    "binomial_probability": (binomial_probability, verify_binomial),
    "compound_interest": (compound_interest, verify_compound),
    "simple_interest": (simple_interest, verify_simple),
    "loan_emi": (loan_emi, verify_emi),
    "discount": (discount, verify_discount),
    "percent_change": (percent_change, verify_percent_change),
    "profit_loss": (profit_loss, verify_profit_loss),
    "sales_tax": (sales_tax, verify_sales_tax),
    "percentage": (percentage, verify_percentage),
    "statistics": (stats, verify_stats),
    "algebra": (algebra, verify_algebra),
    "arithmetic": (arithmetic, verify_arithmetic),
    "scientific": (arithmetic, verify_arithmetic),
}


def run(operation, prompt):
    compute, verify = HANDLERS[operation]
    result = compute(prompt)
    result["verification"] = verify(result)
    return result


def compute_from_params(operation, params):
    """Typed entry point for LLM- or retrieval-extracted parameters (validated)."""
    if operation in ("compound_interest", "simple_interest", "loan_emi"):
        need = ("principal", "rate_percent", "years")
        if any(not isinstance(params.get(k), (int, float)) for k in need):
            raise ParseError("Extracted parameters missing principal/rate_percent/years")
        freq = params.get("frequency", "annually")
        text = (f"principal {params['principal']} at {params['rate_percent']}% for {params['years']} years "
                f"compounded {freq}")
        return run(operation, text)
    if operation == "arithmetic":
        return run("arithmetic", "`" + str(params["expression"]) + "`")
    raise ParseError("Unsupported operation for structured parameters")
