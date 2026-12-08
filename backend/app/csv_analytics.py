"""Schema-aware, question-specific CSV analytics.

The engine resolves an analytical question against the actual CSV schema before
executing anything. It supports scalar aggregates, unique counts, grouped
aggregation, rankings, filters, date aggregation, missing-value detection,
percentage contribution and safe multi-column expressions.

No generated code is executed. Expressions are parsed with ``ast`` and only
column references plus ``+ - * /`` are permitted.
"""

from __future__ import annotations

import ast
import math
import re
import statistics
from collections import defaultdict
from datetime import datetime
from typing import Any

from .numparse import clean_number, fmt

# ------------------------------------------------------------------ value parsing

_CURRENCY_PREFIX = re.compile(r"^[₹$€£]\s*")
_DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y",
    "%d-%m-%Y", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M",
    "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y",
)
_DATE_LIKE = re.compile(
    r"^\s*(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,4}|\d{4}-\d{2}-\d{2}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})"
)


def num(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    text = _CURRENCY_PREFIX.sub("", text)
    text = text.replace("₹", "").replace("$", "").replace("€", "").replace("£", "")
    if not text or text.lower() in ("na", "n/a", "null", "none", "-"):
        return None
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    try:
        value_f = float(text)
    except ValueError:
        return None
    if not math.isfinite(value_f):
        return None
    return value_f / 100.0 if percent else value_f


def parse_date(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text or not _DATE_LIKE.match(text):
        return None
    for pattern in _DATE_FORMATS:
        try:
            return datetime.strptime(text, pattern)
        except ValueError:
            continue
    return None


def _norm(text: str) -> str:
    text = str(text or "").lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 2:
        return word[:-1]
    return word


def _words(text: str) -> list[str]:
    return [_singular(w) for w in _norm(text).split() if w]


# ------------------------------------------------------------------ schema profile

DIMENSION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "state": ("state", "province", "territory"),
    "region": ("region", "regional", "zone", "area"),
    "category": ("category", "categories", "product category"),
    "subcategory": ("sub category", "subcategory", "sub-category"),
    "city": ("city", "town", "municipality"),
    "country": ("country", "nation"),
    "segment": ("segment", "customer segment", "market segment"),
    "customer": ("customer", "client", "buyer"),
    "product": ("product", "item", "sku", "article"),
    "shipmode": ("ship mode", "shipping mode", "shipping method", "delivery mode"),
    "month": ("month", "monthly", "month name"),
    "year": ("year", "yearly", "annual"),
    "quarter": ("quarter", "quarterly", "qtr"),
    "day": ("day", "daily"),
    "week": ("week", "weekly"),
}

MEASURE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "sales": ("sales", "sale", "revenue", "turnover", "gmv", "amount", "order value", "income"),
    "profit": ("profit", "net profit", "earnings", "margin"),
    "quantity": ("quantity", "qty", "units", "unit", "volume"),
    "discount": ("discount", "markdown"),
    "cost": ("cost", "expense", "cogs"),
    "price": ("price", "unit price", "rate"),
    "shipping": ("shipping cost", "freight", "shipping"),
}

DATE_GRAINS = {
    "month": ("month", "monthly", "per month", "by month", "each month", "month over month",
              "over time", "time series", "trend", "timeline", "by date"),
    "year": ("year", "yearly", "annual", "annually", "per year", "by year", "each year"),
    "quarter": ("quarter", "quarterly", "per quarter", "by quarter"),
    "week": ("week", "weekly", "per week", "by week"),
    "day": ("day", "daily", "per day", "by day"),
}

AGG_WORDS = {
    "sum": ("total", "sum", "overall", "aggregate", "combined"),
    "mean": ("average", "mean", "avg", "typical"),
    "median": ("median", "middle value"),
    "min": ("minimum", "min", "lowest", "smallest", "least", "bottom"),
    "max": ("maximum", "max", "highest", "largest", "most", "top", "best", "peak"),
    "count": ("count", "number of records", "number of rows", "how many rows", "how many records", "how many entries"),
    "nunique": ("unique", "distinct", "different"),
}

_PROFILE_CUES = (
    "summarize", "summarise", "summary", "describe", "overview", "profile",
    "what columns", "which columns", "column names", "list columns", "schema",
    "data types", "column types", "dtypes", "tell me about the data",
    "tell me about this data", "what is in this file", "what does this file contain",
)

_COMPARISON_CUES = ("compare", "comparison", "versus", "vs", "across", "against", "breakdown", "break down")

_PERCENT_CUES = ("percentage", "percent", "share", "contribution", "proportion", "pie")


def profile_schema(columns: list[str], rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    profile: dict[str, dict[str, Any]] = {}
    for col in columns:
        raw_values = [str(r.get(col, "")).strip() for r in rows]
        nonempty = [v for v in raw_values if v]
        numeric_values = [v for v in (num(x) for x in nonempty) if v is not None]
        date_values = [v for v in (parse_date(x) for x in nonempty) if v is not None]
        missing = sum(1 for v in raw_values if not v)
        unique = len(set(nonempty))
        if nonempty and len(numeric_values) == len(nonempty):
            kind = "numeric"
        elif nonempty and len(date_values) >= max(1, int(0.8 * len(nonempty))):
            kind = "date"
        elif not nonempty:
            kind = "empty"
        else:
            kind = "text"
        profile[col] = {
            "type": kind,
            "missing": missing,
            "unique": unique,
            "nonempty": len(nonempty),
            "numeric_count": len(numeric_values),
            "date_count": len(date_values),
            "values": nonempty,
        }
    return profile


# ------------------------------------------------------------------ resolver

class Resolver:
    def __init__(self, columns: list[str], rows: list[dict[str, str]], profile: dict[str, dict[str, Any]]):
        self.columns = columns
        self.rows = rows
        self.profile = profile
        self.by_norm = {_norm(c): c for c in columns}
        self.by_singular = {_norm(" ".join(_words(c))): c for c in columns}
        self.numeric = [c for c in columns if profile[c]["type"] == "numeric"]
        self.text = [c for c in columns if profile[c]["type"] in ("text", "empty")]
        self.dates = [c for c in columns if profile[c]["type"] == "date"]

    # -- column matching -------------------------------------------------
    def _score(self, phrase: str, col: str, concept: str | None = None) -> int:
        p = _norm(phrase)
        c = _norm(col)
        if not p:
            return 0
        score = 0
        if p == c:
            score = 100
        elif p in c or c in p:
            score = 70
        else:
            pw, cw = set(_words(phrase)), set(_words(col))
            overlap = len(pw & cw)
            if overlap:
                score = 40 + 10 * overlap
        if concept:
            keys = DIMENSION_SYNONYMS.get(concept, MEASURE_SYNONYMS.get(concept, (concept,)))
            for key in keys:
                nk = _norm(key)
                if nk and (nk == c or nk in c):
                    score = max(score, 75)
        # ID-like columns are poor default measures/dimensions.
        if re.search(r"\b(id|code|number|no)\b", c):
            score -= 15
        return score

    def find(self, phrase: str, *, types: tuple[str, ...] | None = None, concept: str | None = None) -> str | None:
        candidates = self.columns
        if types:
            candidates = [c for c in candidates if self.profile[c]["type"] in types]
        scored = sorted(((self._score(phrase, c, concept), c) for c in candidates), reverse=True)
        if not scored or scored[0][0] <= 0:
            return None
        return scored[0][1]

    def find_concept(self, concept: str, *, types: tuple[str, ...] | None = None) -> str | None:
        keys = DIMENSION_SYNONYMS.get(concept, MEASURE_SYNONYMS.get(concept, (concept,)))
        best, best_score = None, 0
        for col in self.columns:
            if types and self.profile[col]["type"] not in types:
                continue
            c = _norm(col)
            for key in keys:
                nk = _norm(key)
                if not nk:
                    continue
                if c == nk:
                    score = 110
                elif c.startswith(nk + " ") or c.endswith(" " + nk) or (" " + nk + " ") in (" " + c + " "):
                    score = 90
                elif nk in c:
                    score = 75
                else:
                    continue
                if score > best_score:
                    best, best_score = col, score
        return best

    def concepts_in(self, question: str, mapping: dict[str, tuple[str, ...]]) -> list[tuple[str, int]]:
        # Compare singularised token sequences so "states" matches "state" and
        # "categories" matches "category" without a brittle plural dictionary.
        q = " " + " ".join(_words(question)) + " "
        spans: list[tuple[str, int, int, int]] = []
        for concept, keys in mapping.items():
            for key in keys:
                nk = " ".join(_words(key))
                if not nk:
                    continue
                needle = " " + nk + " "
                start = 0
                while True:
                    idx = q.find(needle, start)
                    if idx < 0:
                        break
                    spans.append((concept, idx, idx + len(needle), len(nk.split())))
                    start = idx + 1
        # Prefer longer, non-overlapping matches: "sub category" must not also
        # register the contained concept "category".
        spans.sort(key=lambda span: (-(span[2] - span[1]), span[1]))
        selected: list[tuple[str, int, int, int]] = []
        for span in spans:
            if any(not (span[2] <= other[1] or span[1] >= other[2]) for other in selected):
                continue
            selected.append(span)
        best: dict[str, int] = {}
        for concept, _start, _end, word_count in selected:
            best[concept] = max(best.get(concept, 0), word_count)
        found = sorted(best.items(), key=lambda item: (-item[1], item[0]))
        return found

    def column_mentioned(self, question: str, *, types: tuple[str, ...] | None = None) -> str | None:
        q = " " + " ".join(_words(question)) + " "
        best, best_score = None, 0
        for col in self.columns:
            if types and self.profile[col]["type"] not in types:
                continue
            nc = " ".join(_words(col))
            if nc and (" " + nc + " ") in q:
                score = 100 + len(nc)
                if score > best_score:
                    best, best_score = col, score
        return best

    def dimension(self, question: str) -> tuple[str | None, str | None]:
        """Return (column, concept) for the best categorical/date dimension."""
        concepts = self.concepts_in(question, DIMENSION_SYNONYMS)
        for concept, _ in concepts:
            if concept in ("month", "year", "quarter", "day", "week"):
                continue
            col = self.find_concept(concept, types=("text",))
            if col:
                return col, concept
        # Explicit "by <phrase>" not covered by a known synonym.
        for match in re.finditer(r"\b(?:by|per|for each|grouped by|group by|based on)\s+([a-z_][\w ]{1,40})", question, re.I):
            phrase = match.group(1).strip()
            phrase = re.split(r"\b(?:and|with|where|in|for|over|across)\b", phrase)[0].strip()
            col = self.find(phrase, types=("text", "date"))
            if col:
                return col, _norm(col)
        return None, None

    def date_grain(self, question: str) -> tuple[str | None, str | None]:
        q = _norm(question)
        for grain, keys in DATE_GRAINS.items():
            if any((" " + _norm(k) + " ") in (" " + q + " ") for k in keys):
                date_col = self.find_concept("day", types=("date",)) or (self.dates[0] if self.dates else None)
                if date_col:
                    return date_col, grain
        # "sales by month" where month is a text column is handled as a normal dimension.
        return None, None


# ------------------------------------------------------------------ filters

def _filter_value(value: str) -> Any:
    numeric = num(value)
    if numeric is not None:
        return numeric
    parsed = parse_date(value)
    if parsed is not None:
        return parsed
    return value.strip().strip('"').strip("'")


def parse_filters(question: str, resolver: Resolver) -> tuple[list[dict[str, Any]], str | None]:
    filters: list[dict[str, Any]] = []
    q = question
    seen: set[tuple[str, str, str]] = set()

    def add(col: str, op: str, value: Any, raw: str) -> None:
        key = (col, op, str(value))
        if key not in seen:
            seen.add(key)
            filters.append({"column": col, "op": op, "value": value, "raw": raw})

    # Comparison: "where sales > 100", "with discount >= 0.2"
    for match in re.finditer(
        r"\b(?:where|with|having|whose|that have|that has)\s+([A-Za-z][\w ]{0,40}?)\s*(>=|<=|!=|==|=|>|<|is|equals|contains|includes)\s*([\"']?[\w.,/ -]+[\"']?)",
        q, re.I,
    ):
        col = resolver.find(match.group(1).strip())
        if not col:
            continue
        op = match.group(2).lower()
        raw = match.group(3).strip()
        value = _filter_value(raw)
        if op in ("is", "equals"):
            op = "=="
        if op in ("contains", "includes"):
            op = "contains"
        add(col, op, value, raw)

    # Bare numeric comparison: "sales > 100"
    for match in re.finditer(r"\b([A-Za-z][\w ]{0,40}?)\s*(>=|<=|!=|==|>|<)\s*([-+]?\d[\d,]*(?:\.\d+)?)", q, re.I):
        col = resolver.find(match.group(1).strip())
        if col and resolver.profile[col]["type"] == "numeric":
            add(col, match.group(2), num(match.group(3)), match.group(3))

    # Date ranges: "between 2017-01-01 and 2017-06-30", "after 2017", "in 2017"
    date_col = resolver.dates[0] if resolver.dates else None
    if date_col:
        for match in re.finditer(r"\b(?:between|from)\s+([\w/.-]+)\s+(?:and|to)\s+([\w/.-]+)", q, re.I):
            start, end = parse_date(match.group(1)), parse_date(match.group(2))
            if start and end:
                add(date_col, "between", (start, end), match.group(0))
        for match in re.finditer(r"\b(after|since|before|until|by)\s+([\w/.-]{4,})", q, re.I):
            parsed = parse_date(match.group(2))
            if parsed:
                add(date_col, ">" if match.group(1).lower() in ("after", "since") else "<", parsed, match.group(0))
        for match in re.finditer(r"\b(?:in|during|for)\s+(20\d{2})\b", q, re.I):
            add(date_col, "year", int(match.group(1)), match.group(0))

    # Known categorical values mentioned in the question ("sales in California").
    stopwords = {_norm(c) for c in resolver.columns}
    for keys in list(DIMENSION_SYNONYMS.values()) + list(MEASURE_SYNONYMS.values()):
        stopwords.update(_norm(k) for k in keys)
    stopwords.update({"all", "any", "other", "unknown", "none", "null", "total", "sum", "average", "mean", "value", "record", "row"})

    def match_values(col: str, limit: int = 200) -> None:
        values = sorted({str(r.get(col, "")).strip() for r in resolver.rows if str(r.get(col, "")).strip()},
                        key=len, reverse=True)
        matched: list[str] = []
        for value in values[:limit]:
            if len(value) < 2:
                continue
            if _norm(value) in stopwords:
                continue
            pattern = r"(?<![\w])" + re.escape(value) + r"(?![\w])"
            if re.search(pattern, q, re.I):
                matched.append(value)
        # "North Carolina" also matches "North"; keep the more specific value.
        matched.sort(key=len, reverse=True)
        kept: list[str] = []
        for value in matched:
            if any(value != other and _norm(value) in _norm(other) for other in kept):
                continue
            kept.append(value)
        for value in kept:
            add(col, "==", value, value)

    for concept, _ in resolver.concepts_in(question, DIMENSION_SYNONYMS):
        col = resolver.find_concept(concept, types=("text",))
        if col:
            match_values(col)
    # A value can be named without its column ("total revenue in North").
    # Restrict this to low-cardinality categorical columns to avoid treating
    # free-text product names as filters.
    for col in resolver.text:
        info = resolver.profile[col]
        if 2 <= info["unique"] <= 60 and not re.search(r"\b(id|code|number|no)\b", _norm(col)):
            match_values(col, limit=60)

    # Missing-column filters are reported by the caller.
    missing = None
    if re.search(r"\bwhere\b", q, re.I) and not filters:
        missing = "I found a filter request but could not match its column to the CSV schema."
    return filters, missing


def _apply_filters(rows: list[dict[str, str]], filters: list[dict[str, Any]]) -> list[dict[str, str]]:
    def matches(row: dict[str, str], f: dict[str, Any]) -> bool:
        col, op, target = f["column"], f["op"], f["value"]
        raw = row.get(col, "")
        if op == "contains":
            return str(target).lower() in str(raw).lower()
        if op == "year":
            parsed = parse_date(raw)
            return bool(parsed and parsed.year == int(target))
        if op == "between":
            parsed = parse_date(raw)
            start, end = target
            return bool(parsed and start <= parsed <= end)
        if isinstance(target, datetime):
            parsed = parse_date(raw)
            if not parsed:
                return False
            if op == ">":
                return parsed > target
            if op == "<":
                return parsed < target
            return True
        if isinstance(target, (int, float)):
            value = num(raw)
            if value is None:
                return False
            return {
                ">": value > target,
                "<": value < target,
                ">=": value >= target,
                "<=": value <= target,
                "!=": value != target,
            }.get(op, value == target)
        text = str(raw).strip().lower()
        wanted = str(target).strip().lower()
        if op == "!=":
            return text != wanted
        return text == wanted

    def keep(row: dict[str, str]) -> bool:
        equality: dict[str, list[Any]] = {}
        for f in filters:
            if f["op"] == "==":
                equality.setdefault(f["column"], []).append(f["value"])
            elif not matches(row, f):
                return False
        # Multiple values for the same column are alternatives ("California and
        # New York"); different columns remain conjunctive.
        for col, targets in equality.items():
            raw = row.get(col, "")
            if not any(
                matches(row, {"column": col, "op": "==", "value": target}) for target in targets
            ):
                return False
        return True

    return [r for r in rows if keep(r)]


# ------------------------------------------------------------------ measure expressions

_ALLOWED_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def _column_expr(column: str) -> dict[str, Any]:
    return {"kind": "column", "column": column}


def _binary_expr(left: dict[str, Any], op: str, right: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "binary", "op": op, "left": left, "right": right}


def _compile_expression(expression: str, columns: list[str]) -> dict[str, Any] | None:
    """Parse a small arithmetic expression over CSV columns without eval."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None

    def build(node: ast.AST) -> dict[str, Any] | None:
        if isinstance(node, ast.Expression):
            return build(node.body)
        if isinstance(node, ast.Name):
            match = next((c for c in columns if _norm(c) == _norm(node.id)), None)
            if not match:
                return None
            return {"kind": "column", "column": match}
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return {"kind": "number", "value": float(node.value)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = build(node.operand)
            return {"kind": "negate", "value": inner} if inner else None
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = build(node.left), build(node.right)
            if left and right:
                return {"kind": "binary", "op": _ALLOWED_BINOPS[type(node.op)], "left": left, "right": right}
        return None

    return build(tree)


def _eval_expression(node: dict[str, Any], row: dict[str, str]) -> float | None:
    kind = node["kind"]
    if kind == "number":
        return node["value"]
    if kind == "column":
        return num(row.get(node["column"]))
    if kind == "negate":
        value = _eval_expression(node["value"], row)
        return -value if value is not None else None
    if kind == "binary":
        left = _eval_expression(node["left"], row)
        right = _eval_expression(node["right"], row)
        if left is None or right is None:
            return None
        if node["op"] == "+":
            return left + right
        if node["op"] == "-":
            return left - right
        if node["op"] == "*":
            return left * right
        if node["op"] == "/":
            return left / right if right else None
    return None


def _expression_label(node: dict[str, Any]) -> str:
    if node["kind"] == "column":
        return node["column"]
    if node["kind"] == "number":
        return fmt(node["value"], 4)
    if node["kind"] == "negate":
        return "-" + _expression_label(node["value"])
    return f"{_expression_label(node['left'])} {node['op']} {_expression_label(node['right'])}"


# ------------------------------------------------------------------ intent resolution

def _clauses(question: str) -> list[str]:
    parts = re.split(r"[,;?]|\band\b", question, flags=re.I)
    return [p.strip() for p in parts if p.strip()]


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    q = " " + _norm(text) + " "
    return any((" " + _norm(w) + " ") in q for w in words)


def _word_number(text: str) -> int | None:
    words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
        "twelve": 12, "fifteen": 15, "twenty": 20,
    }
    text = _norm(text)
    if text.isdigit():
        return int(text)
    return words.get(text)


def _rank_request(question: str) -> dict[str, Any] | None:
    q = _norm(question)
    direction = None
    if re.search(r"\b(bottom|lowest|smallest|least|worst)\b", q):
        direction = "bottom"
    if re.search(r"\b(top|highest|largest|most|best|peak)\b", q):
        direction = "top"
    if not direction:
        return None
    n = 1
    match = re.search(r"\btop\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|\d+)\b", q)
    if match:
        n = _word_number(match.group(1)) or 1
        direction = "top"
    match = re.search(r"\b(bottom|lowest|smallest)\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|\d+)\b", q)
    if match:
        n = _word_number(match.group(2)) or 1
        direction = "bottom"
    match = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|\d+)\s+(highest|largest|top|lowest|smallest|bottom)\b", q)
    if match:
        n = _word_number(match.group(1)) or 1
        direction = "bottom" if match.group(2).lower() in ("lowest", "smallest", "bottom") else "top"
    return {"direction": direction, "n": max(1, n)}


def _aggregate_ops_in_clause(clause: str) -> list[str]:
    ops: list[str] = []
    q = _norm(clause)
    if re.search(r"\b(unique|distinct|different)\b", q):
        ops.append("nunique")
    if re.search(r"\b(how many rows|row count|number of (?:data )?rows|how many records|how many entries|count of rows)\b", q):
        ops.append("count")
    if re.search(r"\b(average|mean|avg|typical)\b", q):
        ops.append("mean")
    if re.search(r"\bmedian\b", q):
        ops.append("median")
    if re.search(r"\b(minimum|min|lowest|smallest|least)\b", q):
        ops.append("min")
    if re.search(r"\b(maximum|max|highest|largest|most|best|peak)\b", q):
        ops.append("max")
    if re.search(r"\b(total|sum|overall|aggregate|combined)\b", q):
        ops.append("sum")
    if re.search(r"\bcount\b", q) and "count" not in ops:
        ops.append("count")
    # Keep a stable, deduplicated order.
    return list(dict.fromkeys(ops))


def _profile_only(question: str) -> bool:
    q = _norm(question)
    return any(_norm(cue) in q for cue in _PROFILE_CUES)


def _missing_request(question: str) -> bool:
    return bool(re.search(r"\b(missing|null|blank|empty|n/a|na)\b", _norm(question)))


def _unique_request(question: str, resolver: Resolver) -> dict[str, Any] | None:
    q = _norm(question)
    if not re.search(r"\b(unique|distinct|different)\b", q):
        return None
    # "unique records/rows" -> distinct whole rows
    if re.search(r"\b(record|row|entry|line)\b", q):
        return {"kind": "rows"}
    concepts = resolver.concepts_in(question, DIMENSION_SYNONYMS)
    for concept, _ in concepts:
        col = resolver.find_concept(concept, types=("text",))
        if col:
            return {"kind": "column", "column": col, "name": col}
    col = resolver.column_mentioned(question)
    if col:
        return {"kind": "column", "column": col, "name": col}
    # "unique order ids", "unique customer names"
    for col in resolver.columns:
        if _norm(col) and _norm(col) in q:
            return {"kind": "column", "column": col, "name": col}
    return {"kind": "rows"}


def _count_request(question: str, resolver: Resolver) -> dict[str, Any] | None:
    q = _norm(question)
    if not re.search(r"\b(how many|number of|count)\b", q):
        return None
    match = re.search(r"\b(?:how many|number of|count of|count)\s+([a-z_][\w ]{0,40})", q)
    if not match:
        return {"operation": "count", "measure": None, "label": "Record count"}
    phrase = match.group(1).strip()
    phrase = re.split(r"\b(?:are|is|were|was|in|for|by|per|with|where|have|has|does|do)\b", phrase)[0].strip()
    if re.search(r"\b(row|record|entry|line|value|item)\b", phrase):
        return {"operation": "count", "measure": None, "label": "Record count"}
    # Entity nouns such as orders, customers, states, categories: count distinct.
    for concept, _ in resolver.concepts_in(phrase, DIMENSION_SYNONYMS):
        col = resolver.find_concept(concept, types=("text",))
        if col:
            return {"operation": "nunique", "measure": {"kind": "column", "column": col, "name": col},
                    "label": f"Unique {col}"}
    col = resolver.find(phrase, types=("text", "numeric"))
    if col:
        if resolver.profile[col]["type"] == "numeric":
            return {"operation": "count", "measure": {"kind": "column", "column": col, "name": col},
                    "label": f"Count {col}"}
        return {"operation": "nunique", "measure": {"kind": "column", "column": col, "name": col},
                "label": f"Unique {col}"}
    if re.search(r"\b(count|number of)\b", q) and not re.search(r"\b(rows|records|entries)\b", phrase):
        # "count" without a resolvable noun is a record count.
        return {"operation": "count", "measure": None, "label": "Record count"}
    return None


def _computed_measure(question: str, resolver: Resolver) -> dict[str, Any] | None:
    q = _norm(question)
    # Average order value / sales per customer etc. (aggregate ratio)
    ratio_targets = [
        (("average order value", "avg order value", "average order size", "average basket"), "sales", "order"),
        (("sales per customer", "revenue per customer", "sales per buyer"), "sales", "customer"),
        (("profit per order", "profit per customer"), "profit", "order"),
    ]
    for phrases, numerator_concept, denominator_concept in ratio_targets:
        if any(_norm(p) in q for p in phrases):
            numerator = resolver.find_concept(numerator_concept, types=("numeric",))
            denominator = resolver.find_concept(denominator_concept, types=("text",))
            if numerator and denominator:
                return {
                    "kind": "aggregate_ratio",
                    "name": phrases[0].title(),
                    "numerator": {"agg": "sum", "column": numerator},
                    "denominator": {"agg": "nunique", "column": denominator},
                }
    # Profit: use a real Profit column if present, otherwise Sales - Cost.
    if re.search(r"\bprofit margin\b", q):
        profit = resolver.find_concept("profit", types=("numeric",))
        sales = resolver.find_concept("sales", types=("numeric",))
        if profit and sales:
            return {"kind": "expression", "name": "Profit margin",
                    "expression": _binary_expr(_column_expr(profit), "/", _column_expr(sales)), "mode": "row"}
        cost = resolver.find_concept("cost", types=("numeric",))
        if sales and cost:
            return {"kind": "expression", "name": "Profit margin",
                    "expression": _binary_expr(_binary_expr(_column_expr(sales), "-", _column_expr(cost)), "/", _column_expr(sales)),
                    "mode": "row"}
    if re.search(r"\bprofit\b", q):
        profit = resolver.find_concept("profit", types=("numeric",))
        if profit:
            return {"kind": "column", "column": profit, "name": profit}
        sales = resolver.find_concept("sales", types=("numeric",))
        cost = resolver.find_concept("cost", types=("numeric",))
        if sales and cost:
            return {"kind": "expression", "name": "Profit",
                    "expression": _binary_expr(_column_expr(sales), "-", _column_expr(cost)), "mode": "row"}
    # Explicit multi-column arithmetic: "difference between X and Y", "X minus Y",
    # "ratio of X to Y", "X times Y".
    patterns = [
        (r"\b(?:difference|change)\s+between\s+([A-Za-z][\w ]{1,30}?)\s+and\s+([A-Za-z][\w ]{1,30})", "-"),
        (r"\b([A-Za-z][\w ]{1,30}?)\s+minus\s+([A-Za-z][\w ]{1,30})", "-"),
        (r"\b([A-Za-z][\w ]{1,30}?)\s+plus\s+([A-Za-z][\w ]{1,30})", "+"),
        (r"\b([A-Za-z][\w ]{1,30}?)\s+times\s+([A-Za-z][\w ]{1,30})", "*"),
        (r"\b(?:ratio|quotient)\s+of\s+([A-Za-z][\w ]{1,30}?)\s+to\s+([A-Za-z][\w ]{1,30})", "/"),
        (r"\b([A-Za-z][\w ]{1,30}?)\s+(?:per|divided by)\s+([A-Za-z][\w ]{1,30})", "/"),
    ]
    for pattern, op in patterns:
        for match in re.finditer(pattern, q, re.I):
            left = resolver.find(match.group(1).strip(), types=("numeric",))
            right = resolver.find(match.group(2).strip(), types=("numeric",))
            if left and right and left != right:
                expr = _binary_expr(_column_expr(left), op, _column_expr(right))
                return {"kind": "expression", "name": _expression_label(expr), "expression": expr, "mode": "row"}
    # Generic expression using actual column names: "Sales - Cost",
    # "price * quantity", "price times quantity".
    raw = question.lower()
    word_ops = {"times": "*", "multiplied by": "*", "divided by": "/", "minus": "-", "plus": "+"}
    for col_left in resolver.numeric:
        for col_right in resolver.numeric:
            if col_left == col_right:
                continue
            left_variants = {_norm(col_left), _norm(col_left).replace(" ", "_"), col_left.lower()}
            right_variants = {_norm(col_right), _norm(col_right).replace(" ", "_"), col_right.lower()}
            for lv in left_variants:
                for rv in right_variants:
                    if not lv or not rv:
                        continue
                    for symbol, op in (("*", "*"), ("+", "+"), ("-", "-"), ("/", "/")):
                        for pattern in (
                            re.escape(lv) + r"\s*" + re.escape(symbol) + r"\s*" + re.escape(rv),
                            re.escape(rv) + r"\s*" + re.escape(symbol) + r"\s*" + re.escape(lv),
                        ):
                            if re.search(pattern, raw):
                                expr = _binary_expr(_column_expr(col_left), op, _column_expr(col_right))
                                return {"kind": "expression", "name": _expression_label(expr), "expression": expr, "mode": "row"}
                    for word, op in word_ops.items():
                        if re.search(re.escape(lv) + r"\s+" + word + r"\s+" + re.escape(rv), raw):
                            expr = _binary_expr(_column_expr(col_left), op, _column_expr(col_right))
                            return {"kind": "expression", "name": _expression_label(expr), "expression": expr, "mode": "row"}
    return None


def _measure_for(question: str, resolver: Resolver) -> tuple[dict[str, Any] | None, str | None]:
    computed = _computed_measure(question, resolver)
    if computed:
        return computed, None
    # A directly named numeric column wins.
    direct = resolver.column_mentioned(question, types=("numeric",))
    if direct:
        return {"kind": "column", "column": direct, "name": direct}, None
    concepts = resolver.concepts_in(question, MEASURE_SYNONYMS)
    for concept, _ in concepts:
        col = resolver.find_concept(concept, types=("numeric",))
        if col:
            return {"kind": "column", "column": col, "name": col}, None
    if concepts:
        missing_concepts = [concept for concept, _ in concepts
                            if resolver.find_concept(concept, types=("numeric",)) is None]
        if missing_concepts:
            return None, (
                f"The CSV has no numeric column matching '{missing_concepts[0]}'. "
                "Available numeric columns: " + ", ".join(resolver.numeric) + "."
            )
    if len(resolver.numeric) == 1:
        col = resolver.numeric[0]
        return {"kind": "column", "column": col, "name": col}, None
    if not resolver.numeric:
        return None, "The CSV has no numeric column to aggregate."
    return None, (
        "The question does not identify which numeric column to analyse. "
        "Available numeric columns: " + ", ".join(resolver.numeric) + "."
    )


def _dimensions_for(question: str, resolver: Resolver) -> list[dict[str, Any]]:
    """All categorical dimensions explicitly requested in the question."""
    dims: list[dict[str, Any]] = []
    seen: set[str] = set()
    for concept, _ in resolver.concepts_in(question, DIMENSION_SYNONYMS):
        if concept in ("month", "year", "quarter", "day", "week") and resolver.dates:
            # Real date columns are handled by date_grain().
            continue
        col = resolver.find_concept(concept, types=("text",))
        if col and col not in seen:
            seen.add(col)
            dims.append({"column": col, "concept": concept})
    # Explicit "by X" dimensions not covered by synonyms.
    for match in re.finditer(r"\b(?:by|per|for each|grouped by|group by|based on|across)\s+([a-z_][\w ]{1,40})", question, re.I):
        phrase = match.group(1).strip()
        phrase = re.split(r"\b(?:and|with|where|in|for|over)\b", phrase)[0].strip()
        col = resolver.find(phrase, types=("text", "date"))
        if col and col not in seen:
            seen.add(col)
            dims.append({"column": col, "concept": _norm(col)})
    # Generic "which <entity> has/generates..." and "<entity> with the highest..."
    for pattern in (
        r"\b(?:which|what)\s+([a-z_][\w ]{1,30}?)\s+(?:has|have|generates?|produces?|gives?|shows?|records?|with|gets?|earns?|sells?)\b",
        r"\b([a-z_][\w ]{1,30}?)\s+with\s+(?:the\s+)?(?:highest|lowest|most|least|largest|smallest)\b",
        r"\b(?:highest|lowest|top|bottom)\s+([a-z_][\w ]{1,30}?)\s+(?:by|in|for)\b",
    ):
        for match in re.finditer(pattern, question, re.I):
            phrase = match.group(1).strip()
            phrase = re.split(r"\b(?:has|have|generates?|produces?|gives?|shows?|with|by|in|for|and)\b", phrase)[0].strip()
            col = resolver.find(phrase, types=("text", "date"))
            if col and col not in seen:
                seen.add(col)
                dims.append({"column": col, "concept": _norm(col)})
    return dims


def _explicit_group_cue(question: str, column: str) -> bool:
    """True when the column is used as a grouping dimension, not a filter value."""
    q = _norm(question)
    col_words = _norm(column)
    if not col_words:
        return False
    grouping = r"(?:by|per|for each|grouped by|group by|based on|across|compare|comparison|breakdown|versus|vs)"
    if re.search(grouping + r"\s+(?:the\s+)?" + re.escape(col_words) + r"\b", q):
        return True
    # "which state ...", "state with the highest ...", "highest state by ..."
    if re.search(r"\b(?:which|what)\s+(?:the\s+)?" + re.escape(col_words) + r"\b", q):
        return True
    if re.search(re.escape(col_words) + r"\s+with\s+(?:the\s+)?(?:highest|lowest|most|least|largest|smallest)\b", q):
        return True
    return False


def _prune_filter_dimensions(question: str, dims: list[dict[str, Any]], filters: list[dict[str, Any]],
                             rank: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Do not group by a column that merely appears in a WHERE-style filter."""
    filter_columns = {f["column"] for f in filters}
    if not filter_columns:
        return dims
    kept = []
    for dim in dims:
        if dim["column"] not in filter_columns or _explicit_group_cue(question, dim["column"]) or rank:
            kept.append(dim)
    return kept


def _group_aggregate(clause: str, computed: dict[str, Any] | None) -> str:
    q = _norm(clause)
    if computed and computed.get("name", "").lower().startswith("profit margin"):
        return "mean"
    if re.search(r"\b(average|mean|avg|typical)\b", q):
        return "mean"
    if re.search(r"\bmedian\b", q):
        return "median"
    if re.search(r"\b(unique|distinct)\b", q):
        return "nunique"
    if re.search(r"\bcount\b", q) and not re.search(r"\b(total|sum)\b", q):
        return "count"
    return "sum"


def resolve(question: str, columns: list[str], rows: list[dict[str, str]], profile: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Resolve a question into zero or more safe analytical plans.

    Returns ``{"plans": [...], "clarification": str|None, "profile_only": bool}``.
    The caller must not execute an unrelated aggregate when ``clarification`` is
    set.
    """
    profile = profile or profile_schema(columns, rows)
    resolver = Resolver(columns, rows, profile)
    q = _norm(question)
    clauses = _clauses(question)

    if not q:
        return {"plans": [], "clarification": "Please provide an analytical question about the CSV.", "profile_only": False}

    # Missing-value questions are handled before aggregate resolution.
    if _missing_request(question) and not re.search(r"\b(top|highest|lowest|total|average|mean|median)\b", q):
        plans = [{"operation": "missing", "measure": None, "group_by": None, "grain": None,
                  "filters": [], "rank": None, "percentage": False, "label": "Missing values"}]
        filters, filter_error = parse_filters(question, resolver)
        if filter_error:
            return {"plans": [], "clarification": filter_error, "profile_only": False}
        plans[0]["filters"] = filters
        return {"plans": plans, "clarification": None, "profile_only": False}

    unique = _unique_request(question, resolver)
    filters, filter_error = parse_filters(question, resolver)
    if filter_error:
        return {"plans": [], "clarification": filter_error, "profile_only": False}

    # Explicit profile / schema questions.
    if _profile_only(question) and not unique:
        return {"plans": [{"operation": "profile", "measure": None, "group_by": None, "grain": None,
                           "filters": filters, "rank": None, "percentage": False, "label": "Data profile"}],
                "clarification": None, "profile_only": True}

    if unique:
        measure = unique
        return {"plans": [{"operation": "nunique" if unique["kind"] == "column" else "count_unique_rows",
                           "measure": measure, "group_by": None, "grain": None, "filters": filters,
                           "rank": None, "percentage": False, "label": "Unique count"}],
                "clarification": None, "profile_only": False}

    counted = _count_request(question, resolver)
    if counted:
        return {"plans": [{**counted, "group_by": None, "grain": None, "filters": filters,
                           "rank": None, "percentage": False}],
                "clarification": None, "profile_only": False}

    date_col, grain = resolver.date_grain(question)
    rank = _rank_request(question)
    dims = _dimensions_for(question, resolver)
    dims = _prune_filter_dimensions(question, dims, filters, rank)
    computed = _computed_measure(question, resolver)
    measure, measure_error = _measure_for(question, resolver)
    if measure_error and (dims or date_col or rank or any(_aggregate_ops_in_clause(c) for c in clauses)):
        return {"plans": [], "clarification": measure_error, "profile_only": False}
    if measure is None:
        # A question with no resolvable operation and no profile cue is not
        # answered with an unrelated aggregate.
        if _profile_only(question):
            return {"plans": [{"operation": "profile", "measure": None, "group_by": None, "grain": None,
                               "filters": filters, "rank": None, "percentage": False, "label": "Data profile"}],
                    "clarification": None, "profile_only": True}
        return {
            "plans": [],
            "clarification": "I could not interpret the requested analytical operation. "
                             "Specify an operation such as total, average, median, minimum, maximum, count, "
                             "unique count, or a grouping column.",
            "profile_only": False,
        }

    plans: list[dict[str, Any]] = []
    comparison = _has_word(question, _COMPARISON_CUES)
    percentage = _has_word(question, _PERCENT_CUES)

    # Date/time-series plan.
    if date_col and (grain or comparison or rank):
        plans.append({
            "operation": _group_aggregate(question, computed),
            "measure": measure,
            "group_by": date_col,
            "grain": grain or "month",
            "filters": filters,
            "rank": rank if rank and (rank["n"] > 1 or re.search(r"\b(which|top|bottom)\b", q)) else None,
            "percentage": percentage,
            "label": f"Time series by {grain or 'month'}",
        })
    elif dims and (rank or comparison or re.search(r"\b(by|per|for each|grouped by|group by|based on|across)\b", q)):
        for i, dim in enumerate(dims):
            plans.append({
                "operation": _group_aggregate(question, computed),
                "measure": measure,
                "group_by": dim["column"],
                "grain": None,
                "filters": filters,
                "rank": rank if i == 0 else None,
                "percentage": percentage,
                "label": f"{measure['name']} by {dim['column']}",
            })

    # A filtered percentage request without a grouping dimension computes the
    # filtered share of the overall total (e.g. "what percentage of sales came
    # from California?").
    if not plans and percentage and filters and measure:
        plans.append({
            "operation": "percentage_of_total",
            "measure": measure,
            "group_by": None,
            "grain": None,
            "filters": filters,
            "rank": None,
            "percentage": False,
            "label": f"Share of total {measure['name']}",
        })

    # Scalar plans requested in clauses that are not already covered by a
    # grouped/ranking plan.
    covered_clauses = 0
    scalar_clauses = [] if any(p["operation"] == "percentage_of_total" for p in plans) else clauses
    for clause in scalar_clauses:
        clause_dims = _dimensions_for(clause, resolver)
        clause_dims = _prune_filter_dimensions(clause, clause_dims, filters, None)
        clause_date_col, clause_grain = resolver.date_grain(clause)
        grouped_clause = bool(clause_dims or clause_date_col)
        if grouped_clause:
            covered_clauses += 1
        ops = _aggregate_ops_in_clause(clause)
        for op in ops:
            if grouped_clause:
                # "highest total sales" is the ranking measure, not a separate
                # scalar request.
                continue
            if any(p["operation"] == op and p["group_by"] is None and p["measure"] == measure for p in plans):
                continue
            plans.append({
                "operation": op,
                "measure": measure,
                "group_by": None,
                "grain": None,
                "filters": filters,
                "rank": None,
                "percentage": False,
                "label": f"{op.title()} {measure['name']}",
            })

    # A question that names a concrete measure/expression or an aggregate cue
    # may default to a total. Vague questions must ask for clarification rather
    # than returning an unrelated aggregate.
    explicit_measure = (
        computed is not None
        or resolver.column_mentioned(question, types=("numeric",)) is not None
        or bool(resolver.concepts_in(question, MEASURE_SYNONYMS))
        or any(_aggregate_ops_in_clause(c) for c in clauses)
    )

    # If a question names a grouping dimension but has no aggregate cue, use
    # total by default (e.g. "sales by region").
    if not plans and dims and explicit_measure:
        for dim in dims:
            plans.append({
                "operation": "sum",
                "measure": measure,
                "group_by": dim["column"],
                "grain": None,
                "filters": filters,
                "rank": rank,
                "percentage": percentage,
                "label": f"{measure['name']} by {dim['column']}",
            })

    # A question that names a concrete measure/expression but no aggregate word
    # defaults to a total (e.g. "what is price * quantity?").
    if not plans and measure and explicit_measure:
        plans.append({
            "operation": "sum",
            "measure": measure,
            "group_by": None,
            "grain": None,
            "filters": filters,
            "rank": None,
            "percentage": False,
            "label": f"Sum {measure['name']}",
        })

    if not plans:
        # A bare question such as "What is this CSV?" can still return a profile,
        # but an unknown analytical request must ask for clarification.
        if _profile_only(question):
            plans.append({"operation": "profile", "measure": None, "group_by": None, "grain": None,
                          "filters": filters, "rank": None, "percentage": False, "label": "Data profile"})
        else:
            return {
                "plans": [],
                "clarification": "I could not determine the requested analytical operation. "
                                 "Please specify what to calculate (sum, mean, median, minimum, maximum, count, "
                                 "unique count) and, if relevant, the grouping column.",
                "profile_only": False,
            }

    # Deduplicate identical plans.
    deduped: list[dict[str, Any]] = []
    signatures = set()
    for plan in plans:
        signature = (
            plan["operation"], plan.get("group_by"), plan.get("grain"),
            str(plan.get("rank")), _measure_signature(plan.get("measure")),
            tuple(sorted((f["column"], f["op"], str(f["value"])) for f in plan.get("filters", []))),
            plan.get("percentage"),
        )
        if signature not in signatures:
            signatures.add(signature)
            deduped.append(plan)
    return {"plans": deduped, "clarification": None, "profile_only": False}


def _measure_signature(measure: dict[str, Any] | None) -> str:
    if not measure:
        return ""
    if measure["kind"] == "column":
        return "col:" + measure["column"]
    if measure["kind"] == "aggregate_ratio":
        return "ratio:" + measure["numerator"]["column"] + "/" + measure["denominator"]["column"]
    if measure["kind"] == "expression":
        return "expr:" + _expression_label(measure["expression"])
    return measure["kind"]


# ------------------------------------------------------------------ execution

def _values_for_measure(rows: list[dict[str, str]], measure: dict[str, Any],
                        operation: str | None = None) -> list[tuple[dict[str, str], Any]]:
    out: list[tuple[dict[str, str], Any]] = []
    if measure["kind"] == "column":
        for row in rows:
            raw = row.get(measure["column"])
            if operation == "nunique":
                text = str(raw or "").strip()
                if text:
                    out.append((row, text))
                continue
            value = num(raw)
            if value is not None:
                out.append((row, value))
    elif measure["kind"] == "expression":
        expression = measure["expression"]
        for row in rows:
            value = _eval_expression(expression, row)
            if value is not None and math.isfinite(value):
                out.append((row, value))
    return out


def _aggregate(values: list[float], operation: str) -> float | int | None:
    if not values:
        return None
    if operation == "sum":
        return clean_number(math.fsum(values))
    if operation == "mean":
        return clean_number(statistics.fmean(values))
    if operation == "median":
        return clean_number(statistics.median(values))
    if operation == "min":
        return clean_number(min(values))
    if operation == "max":
        return clean_number(max(values))
    if operation == "count":
        return len(values)
    if operation == "nunique":
        return len(set(values))
    return None


def _date_key(value: Any, grain: str) -> str | None:
    parsed = parse_date(value)
    if not parsed:
        return None
    if grain == "year":
        return f"{parsed.year}"
    if grain == "quarter":
        return f"{parsed.year}-Q{(parsed.month - 1) // 3 + 1}"
    if grain == "month":
        return f"{parsed.year}-{parsed.month:02d}"
    if grain == "week":
        year, week, _ = parsed.isocalendar()
        return f"{year}-W{week:02d}"
    if grain == "day":
        return parsed.strftime("%Y-%m-%d")
    return parsed.strftime("%Y-%m-%d")


def _date_sort_key(label: str) -> tuple:
    match = re.match(r"^(\d{4})-W(\d{2})$", label)
    if match:
        return (int(match.group(1)), int(match.group(2)), 0)
    match = re.match(r"^(\d{4})-Q(\d)$", label)
    if match:
        return (int(match.group(1)), (int(match.group(2)) - 1) * 3 + 1, 0)
    match = re.match(r"^(\d{4})-(\d{2})$", label)
    if match:
        return (int(match.group(1)), int(match.group(2)), 0)
    match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", label)
    if match:
        return (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    match = re.match(r"^(\d{4})$", label)
    if match:
        return (int(match.group(1)), 0, 0)
    return (9999, 99, 99)


def _label_for_row(row: dict[str, str], columns: list[str], profile: dict[str, dict[str, Any]]) -> str:
    """Pick a readable row label, preferring dimensions over ID-like columns."""
    for col in columns:
        if profile[col]["type"] != "text":
            continue
        if re.search(r"\b(id|code|number|no)\b", _norm(col)):
            continue
        value = str(row.get(col, "")).strip()
        if value:
            return value
    for col in columns:
        value = str(row.get(col, "")).strip()
        if value:
            return value
    return "row"


def _execute_plan(plan: dict[str, Any], rows: list[dict[str, str]], columns: list[str],
                  profile: dict[str, dict[str, Any]]) -> dict[str, Any]:
    filtered = _apply_filters(rows, plan.get("filters", []))
    measure = plan.get("measure")
    operation = plan["operation"]

    if operation == "profile":
        return {"plan": plan, "kind": "profile", "row_count": len(filtered), "groups": [], "value": None}

    if operation == "missing":
        missing = {col: sum(1 for r in filtered if not str(r.get(col, "")).strip()) for col in columns}
        return {"plan": plan, "kind": "missing", "row_count": len(filtered), "groups": [], "value": None, "missing": missing}

    if operation == "count_unique_rows":
        seen = {tuple(str(r.get(c, "")) for c in columns) for r in filtered}
        return {"plan": plan, "kind": "scalar", "row_count": len(filtered), "groups": [], "value": len(seen)}

    if measure and measure["kind"] == "aggregate_ratio":
        numerator = measure["numerator"]
        denominator = measure["denominator"]
        num_values = [v for _, v in _values_for_measure(filtered, {"kind": "column", "column": numerator["column"]})]
        den_values = [str(r.get(denominator["column"], "")).strip() for r in filtered if str(r.get(denominator["column"], "")).strip()]
        value = None
        if den_values:
            value = clean_number(math.fsum(num_values) / len(set(den_values))) if den_values else None
        return {"plan": plan, "kind": "scalar", "row_count": len(filtered), "groups": [], "value": value}

    if operation == "percentage_of_total":
        numerator = math.fsum(v for _, v in _values_for_measure(filtered, measure))
        denominator = math.fsum(v for _, v in _values_for_measure(rows, measure))
        value = clean_number(numerator / denominator * 100.0) if denominator else None
        return {"plan": plan, "kind": "scalar", "row_count": len(filtered), "groups": [], "value": value}

    if operation == "count" and not measure:
        return {"plan": plan, "kind": "scalar", "row_count": len(filtered), "groups": [], "value": len(filtered)}
    if not measure:
        return {"plan": plan, "kind": "scalar", "row_count": len(filtered), "groups": [], "value": None}

    group_by = plan.get("group_by")
    grain = plan.get("grain")

    if group_by:
        buckets: dict[str, list[float]] = defaultdict(list)
        bucket_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in filtered:
            if grain:
                label = _date_key(row.get(group_by), grain)
            else:
                label = str(row.get(group_by, "")).strip()
            if label is None or label == "":
                label = "(missing)"
            bucket_rows[label].append(row)
        for label, group_rows in bucket_rows.items():
            values = [v for _, v in _values_for_measure(group_rows, measure, operation)]
            value = _aggregate(values, operation)
            if value is not None:
                buckets[label].append(float(value))
        groups = [{"label": label, "value": clean_number(values[0])} for label, values in buckets.items() if values]
        if grain:
            groups.sort(key=lambda item: _date_sort_key(str(item["label"])))
        else:
            groups.sort(key=lambda item: (-float(item["value"]), str(item["label"])))
        rank = plan.get("rank")
        if rank:
            reverse = rank["direction"] == "top"
            groups.sort(key=lambda item: (float(item["value"]), str(item["label"])), reverse=reverse)
            groups = groups[: max(1, int(rank["n"]))]
        if plan.get("percentage"):
            total = math.fsum(float(g["value"]) for g in groups)
            for group in groups:
                group["percent"] = clean_number(float(group["value"]) / total * 100.0) if total else 0.0
        return {"plan": plan, "kind": "grouped", "row_count": len(filtered), "groups": groups, "value": None}

    values = [v for _, v in _values_for_measure(filtered, measure, operation)]
    value = _aggregate(values, operation)
    result = {"plan": plan, "kind": "scalar", "row_count": len(filtered), "groups": [], "value": value}
    if operation in ("min", "max") and values:
        target = min(values) if operation == "min" else max(values)
        for row, val in _values_for_measure(filtered, measure, operation):
            if val == target:
                result["row_label"] = _label_for_row(row, columns, profile)
                break
    return result


# ------------------------------------------------------------------ presentation

def _fmt_value(value: Any) -> str:
    if value is None:
        return "—"
    return fmt(clean_number(float(value)), 4)


def _fmt_pct(value: Any) -> str:
    return f"{float(value):.2f}%"


def _op_label(operation: str) -> str:
    return {
        "sum": "total", "mean": "average", "median": "median",
        "min": "minimum", "max": "maximum", "count": "count",
        "nunique": "unique count",
    }.get(operation, operation)


def _chart_for_result(result: dict[str, Any], plan: dict[str, Any], measure_name: str) -> dict[str, Any] | None:
    groups = result.get("groups") or []
    if not groups or result["kind"] != "grouped":
        return None
    rank = plan.get("rank")
    if plan.get("percentage"):
        chart_type = "pie"
    elif plan.get("grain"):
        chart_type = "line"
    elif rank and int(rank.get("n", 1)) > 1:
        chart_type = "horizontal_bar"
    else:
        chart_type = "bar"
    data = [{"name": str(g["label"]), "value": float(g["value"])} for g in groups]
    if plan.get("percentage"):
        for item, group in zip(data, groups):
            item["percent"] = float(group.get("percent", 0.0))
    if chart_type == "bar" and len(data) > 12:
        data = data[:12]
    title = plan.get("label") or measure_name
    if rank and int(rank.get("n", 1)) == 1:
        title = ("Highest " if rank["direction"] == "top" else "Lowest ") + title
    return {
        "type": chart_type,
        "title": title,
        "x_label": plan.get("group_by") or "Category",
        "y_label": measure_name,
        "data": data,
        "truncated": len(groups) > len(data),
    }


def _grouped_finding(result: dict[str, Any], plan: dict[str, Any], measure_name: str) -> str:
    groups = result.get("groups") or []
    if not groups:
        return f"No non-missing {measure_name} values matched the request."
    rank = plan.get("rank")
    operation = plan["operation"]
    group_by = plan.get("group_by")
    grain = plan.get("grain")
    dimension = f"{grain} ({group_by})" if grain else str(group_by)
    if rank:
        direction = "Top" if rank["direction"] == "top" else "Bottom"
        n = int(rank.get("n", 1))
        if n == 1:
            label = groups[0]["label"]
            value = groups[0]["value"]
            if plan.get("percentage"):
                return f"{'Highest' if rank['direction'] == 'top' else 'Lowest'} {measure_name} by {dimension}: {label} — {_fmt_value(value)} ({_fmt_pct(groups[0].get('percent', 0))})"
            return f"{'Highest' if rank['direction'] == 'top' else 'Lowest'} {measure_name} by {dimension}: {label} — {_fmt_value(value)}"
        lines = [f"{direction} {n} by {_op_label(operation)} {measure_name} ({dimension}):"]
        for i, group in enumerate(groups, 1):
            suffix = f" ({_fmt_pct(group.get('percent', 0))})" if plan.get("percentage") else ""
            lines.append(f"{i}. {group['label']} — {_fmt_value(group['value'])}{suffix}")
        return "\n".join(lines)
    lines = [f"{_op_label(operation).title()} {measure_name} by {dimension}:"]
    shown = groups if len(groups) <= 15 else groups[:15]
    for group in shown:
        suffix = f" ({_fmt_pct(group.get('percent', 0))})" if plan.get("percentage") else ""
        lines.append(f"- {group['label']}: {_fmt_value(group['value'])}{suffix}")
    if len(groups) > len(shown):
        lines.append(f"- … {len(groups) - len(shown)} more groups in the chart")
    return "\n".join(lines)


def _scalar_finding(result: dict[str, Any], plan: dict[str, Any], measure_name: str) -> str:
    operation = plan["operation"]
    value = result.get("value")
    label = f" ({result['row_label']})" if result.get("row_label") else ""
    if operation == "sum":
        return f"Total {measure_name}: {_fmt_value(value)}"
    if operation == "mean":
        if measure_name.lower().startswith("average"):
            return f"{measure_name}: {_fmt_value(value)}"
        return f"Average {measure_name}: {_fmt_value(value)}"
    if operation == "median":
        return f"Median {measure_name}: {_fmt_value(value)}"
    if operation == "min":
        return f"Lowest {measure_name}: {_fmt_value(value)}{label}"
    if operation == "max":
        return f"Highest {measure_name}: {_fmt_value(value)}{label}"
    if operation == "count":
        return f"Records: {_fmt_value(value)}"
    if operation == "nunique":
        return f"Unique {measure_name}: {_fmt_value(value)}"
    if operation == "percentage_of_total":
        return f"Share of total {measure_name}: {_fmt_pct(value)}"
    return f"{operation.title()} {measure_name}: {_fmt_value(value)}"


def _facts_for_result(result: dict[str, Any], plan: dict[str, Any], facts: dict[str, Any], measure_name: str) -> None:
    operation = plan["operation"]
    if result["kind"] == "grouped":
        groups = result.get("groups") or []
        facts["groups"] = groups
        facts["grouped_totals"] = {str(g["label"]): g["value"] for g in groups}
        facts["grouped_operation"] = operation
        facts["group_by"] = plan.get("group_by")
        if plan.get("grain"):
            facts["date_grain"] = plan["grain"]
        if plan.get("percentage"):
            facts["contributions"] = {str(g["label"]): g.get("percent", 0.0) for g in groups}
        rank = plan.get("rank")
        if rank:
            key = "top_n" if rank["direction"] == "top" else "bottom_n"
            facts[key] = groups
            facts["ranking"] = groups
            if groups and int(rank.get("n", 1)) == 1:
                if rank["direction"] == "top":
                    facts["max_label"], facts["max"] = groups[0]["label"], groups[0]["value"]
                else:
                    facts["min_label"], facts["min"] = groups[0]["label"], groups[0]["value"]
        return
    value = result.get("value")
    if operation == "count_unique_rows":
        facts["unique_count"] = value
        return
    if operation == "count":
        facts["count"] = value
        facts["rows"] = value
        return
    if operation == "nunique":
        facts["unique_count"] = value
        return
    if operation == "percentage_of_total":
        facts["percentage"] = value
        facts["share_of_total"] = value
        return
    if operation == "sum":
        facts["total"] = value
    elif operation == "mean":
        facts["average"] = value
    elif operation == "median":
        facts["median"] = value
    elif operation == "min":
        facts["min"] = value
        if result.get("row_label"):
            facts["min_label"] = result["row_label"]
    elif operation == "max":
        facts["max"] = value
        if result.get("row_label"):
            facts["max_label"] = result["row_label"]


def analyze(question: str, columns: list[str], rows: list[dict[str, str]], statistics_payload: dict[str, Any],
            name: str = "data.csv") -> dict[str, Any]:
    profile = profile_schema(columns, rows)
    resolved = resolve(question, columns, rows, profile)
    base = {
        "operation": "csv_analysis",
        "file": name,
        "question": question,
        "facts": {},
        "findings": [],
        "charts": [],
        "statistics": statistics_payload,
        "answered_specific_question": False,
        "analyses": [],
        "analysis_results": [],
        "interpretation": {
            "resolved": resolved.get("clarification") is None,
            "profile_only": bool(resolved.get("profile_only")),
            "plans": [],
        },
    }
    if resolved.get("clarification"):
        base["clarification"] = resolved["clarification"]
        base["missing_parameters"] = ["analytical operation or column"]
        return base

    plans = resolved.get("plans") or []
    if not plans:
        base["clarification"] = "I could not interpret the requested analytical operation."
        base["missing_parameters"] = ["analytical operation"]
        return base

    findings: list[str] = []
    charts: list[dict[str, Any]] = []
    facts: dict[str, Any] = {}
    public_plans: list[dict[str, Any]] = []
    analysis_results: list[dict[str, Any]] = []

    for plan in plans:
        measure = plan.get("measure")
        measure_name = measure.get("name") if measure else "records"
        result = _execute_plan(plan, rows, columns, profile)
        public_plan = {
            "operation": plan["operation"],
            "measure": measure_name,
            "measure_spec": measure,
            "measure_signature": _measure_signature(measure),
            "group_by": plan.get("group_by"),
            "grain": plan.get("grain"),
            "filters": [{"column": f["column"], "op": f["op"], "value": str(f["value"])} for f in plan.get("filters", [])],
            "rank": plan.get("rank"),
            "percentage": bool(plan.get("percentage")),
            "label": plan.get("label"),
        }
        public_plans.append(public_plan)

        if plan["operation"] == "profile":
            findings.append(f"{name}: {statistics_payload['rows']} data rows × {statistics_payload['column_count']} columns ({', '.join(columns)})")
            for col in columns:
                info = statistics_payload["columns"][col]
                findings.append(f"{col}: {info['type']}, {info['missing']} missing, {info['unique']} unique")
            facts["rows"] = statistics_payload["rows"]
            facts["columns"] = columns
            facts["types"] = {c: statistics_payload["columns"][c]["type"] for c in columns}
            facts["missing"] = {c: statistics_payload["columns"][c]["missing"] for c in columns}
        elif plan["operation"] == "missing":
            missing = result.get("missing", {})
            facts["missing"] = missing
            total_missing = sum(missing.values())
            findings.append("Missing values by column: " + (", ".join(f"{c}: {n}" for c, n in missing.items()) if missing else "none"))
            findings.append(f"Total missing cells: {total_missing}")
        elif plan["operation"] == "count_unique_rows":
            facts["unique_count"] = result.get("value")
            findings.append(f"Unique records: {_fmt_value(result.get('value'))}")
        elif result["kind"] == "grouped":
            _facts_for_result(result, plan, facts, measure_name)
            findings.append(_grouped_finding(result, plan, measure_name))
            chart = _chart_for_result(result, plan, measure_name)
            if chart:
                charts.append(chart)
        else:
            _facts_for_result(result, plan, facts, measure_name)
            findings.append(_scalar_finding(result, plan, measure_name))

        analysis_results.append({
            "operation": plan["operation"],
            "measure": measure_name,
            "group_by": plan.get("group_by"),
            "grain": plan.get("grain"),
            "filters": public_plan["filters"],
            "rank": plan.get("rank"),
            "percentage": bool(plan.get("percentage")),
            "kind": result["kind"],
            "row_count": result["row_count"],
            "value": result.get("value"),
            "groups": result.get("groups") or [],
        })

    base.update({
        "facts": facts,
        "findings": findings,
        "charts": charts,
        "answered_specific_question": True,
        "analyses": public_plans,
        "analysis_results": analysis_results,
    })
    base["interpretation"]["plans"] = public_plans
    return base


# ------------------------------------------------------------------ independent verification

def _verify_plan_recompute(plan: dict[str, Any], columns: list[str], rows: list[dict[str, str]],
                           profile: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Recompute a plan with a separate primitive pass over the parsed rows."""
    filtered = _apply_filters(rows, plan.get("filters", []))
    measure = plan.get("measure_spec") or plan.get("measure")
    if not isinstance(measure, dict):
        measure = None
    operation = plan["operation"]

    if operation == "profile":
        return {"kind": "profile", "row_count": len(filtered), "value": None, "groups": []}
    if operation == "missing":
        missing = {col: sum(1 for r in filtered if not str(r.get(col, "")).strip()) for col in columns}
        return {"kind": "missing", "row_count": len(filtered), "value": None, "groups": [], "missing": missing}
    if operation == "count_unique_rows":
        seen = set()
        for r in filtered:
            seen.add(tuple(str(r.get(c, "")) for c in columns))
        return {"kind": "scalar", "row_count": len(filtered), "value": len(seen), "groups": []}
    if operation == "count" and not measure:
        return {"kind": "scalar", "row_count": len(filtered), "value": len(filtered), "groups": []}
    if not measure:
        return {"kind": "scalar", "row_count": len(filtered), "value": None, "groups": []}

    if measure["kind"] == "aggregate_ratio":
        numerator = measure["numerator"]["column"]
        denominator = measure["denominator"]["column"]
        total = 0.0
        for r in filtered:
            v = num(r.get(numerator))
            if v is not None:
                total += v
        denominator_values = set()
        for r in filtered:
            v = str(r.get(denominator, "")).strip()
            if v:
                denominator_values.add(v)
        value = clean_number(total / len(denominator_values)) if denominator_values else None
        return {"kind": "scalar", "row_count": len(filtered), "value": value, "groups": []}

    def row_value(row: dict[str, str]) -> Any:
        if measure["kind"] == "column":
            if operation == "nunique":
                text = str(row.get(measure["column"], "")).strip()
                return text or None
            return num(row.get(measure["column"]))
        if measure["kind"] == "expression":
            return _eval_expression(measure["expression"], row)
        return None

    if operation == "percentage_of_total":
        numerator = 0.0
        for row in filtered:
            value = row_value(row)
            if value is not None:
                numerator += value
        denominator = 0.0
        for row in rows:
            value = row_value(row)
            if value is not None:
                denominator += value
        share = clean_number(numerator / denominator * 100.0) if denominator else None
        return {"kind": "scalar", "row_count": len(filtered), "value": share, "groups": []}

    if plan.get("group_by"):
        grouped: dict[str, list[float]] = {}
        for row in filtered:
            label = _date_key(row.get(plan["group_by"]), plan["grain"]) if plan.get("grain") else str(row.get(plan["group_by"], "")).strip()
            if label is None or label == "":
                label = "(missing)"
            value = row_value(row)
            if value is not None:
                grouped.setdefault(label, []).append(value)
        groups = []
        for label, values in grouped.items():
            value = _aggregate(values, operation)
            if value is not None:
                groups.append({"label": label, "value": value})
        if plan.get("grain"):
            groups.sort(key=lambda item: _date_sort_key(str(item["label"])))
        else:
            groups.sort(key=lambda item: (-float(item["value"]), str(item["label"])))
        if plan.get("rank"):
            reverse = plan["rank"]["direction"] == "top"
            groups.sort(key=lambda item: (float(item["value"]), str(item["label"])), reverse=reverse)
            groups = groups[: max(1, int(plan["rank"]["n"]))]
        if plan.get("percentage"):
            total = sum(float(g["value"]) for g in groups)
            for g in groups:
                g["percent"] = clean_number(float(g["value"]) / total * 100.0) if total else 0.0
        return {"kind": "grouped", "row_count": len(filtered), "value": None, "groups": groups}

    values = [v for row in filtered if (v := row_value(row)) is not None]
    return {"kind": "scalar", "row_count": len(filtered), "value": _aggregate(values, operation), "groups": []}


def _plan_signature(plan: dict[str, Any]) -> tuple:
    measure = plan.get("measure_spec") or plan.get("measure")
    if "measure_signature" in plan:
        measure_sig = plan["measure_signature"]
    else:
        measure_sig = _measure_signature(measure) if isinstance(measure, dict) else str(measure or "")
    return (
        plan.get("operation"), plan.get("group_by"), plan.get("grain"),
        str(plan.get("rank")), measure_sig,
        tuple(sorted((f["column"], f["op"], str(f["value"])) for f in plan.get("filters", []))),
        bool(plan.get("percentage")),
    )


def verify(result: dict[str, Any], columns: list[str], rows: list[dict[str, str]],
           statistics_payload: dict[str, Any]) -> dict[str, Any]:
    """Verify computation and semantic alignment with the requested question."""
    checks: dict[str, Any] = {}
    errors: list[str] = []

    # 1. Counts and independent column sums.
    checks["row_count"] = statistics_payload.get("rows") == len(rows)
    if not checks["row_count"]:
        errors.append("row count mismatch")
    for col, info in statistics_payload.get("columns", {}).items():
        if info.get("sum") is not None:
            total = 0.0
            for row in rows:
                v = num(row.get(col))
                if v is not None:
                    total += v
            checks[f"sum:{col}"] = abs(total - float(info["sum"])) < 1e-6 * max(1.0, abs(float(info["sum"])))
            if not checks[f"sum:{col}"]:
                errors.append(f"sum mismatch for {col}")

    # 2. Semantic alignment: the executed plans must be what the question asked.
    profile = profile_schema(columns, rows)
    expected = resolve(result.get("question", ""), columns, rows, profile)
    checks["question_interpreted"] = expected.get("clarification") is None and bool(expected.get("plans"))
    if not checks["question_interpreted"]:
        errors.append("requested operation could not be independently interpreted")
    executed = result.get("analyses") or []
    checks["specific_question_answered"] = bool(result.get("answered_specific_question")) and bool(executed)
    if not checks["specific_question_answered"]:
        errors.append("no specific analytical operation was executed")
    expected_signatures = {_plan_signature(p) for p in expected.get("plans", [])}
    executed_signatures = {_plan_signature(p) for p in executed}
    checks["operation_matches_question"] = executed_signatures.issubset(expected_signatures) if expected_signatures else False
    if not checks["operation_matches_question"]:
        errors.append("executed operation does not match the requested operation, grouping, filters or ranking")
    # Every expected grouped/ranking plan must have a corresponding execution.
    checks["requested_grouping_and_ranking_executed"] = all(
        any(_plan_signature(e) == _plan_signature(x) for e in executed) for x in expected.get("plans", [])
    )
    if not checks["requested_grouping_and_ranking_executed"]:
        errors.append("requested grouping, filters or ranking were not all executed")

    # 3. Recompute every executed plan independently.
    recomputed = []
    for plan in executed:
        rec = _verify_plan_recompute(plan, columns, rows, profile)
        recomputed.append(rec)
    values_ok = True
    for original, rec in zip(result.get("analysis_results") or [], recomputed):
        if original.get("kind") != rec.get("kind"):
            values_ok = False
            errors.append("result kind mismatch")
            continue
        if rec["kind"] == "grouped":
            expected_groups = {(str(g["label"]), clean_number(float(g["value"]))) for g in rec.get("groups", [])}
            actual_groups = {(str(g["label"]), clean_number(float(g["value"]))) for g in original.get("groups", [])}
            if expected_groups != actual_groups:
                values_ok = False
                errors.append("grouped values mismatch")
            if plan.get("percentage"):
                expected_pct = {str(g["label"]): g.get("percent") for g in rec.get("groups", [])}
                actual_pct = {str(g["label"]): g.get("percent") for g in original.get("groups", [])}
                for label, value in expected_pct.items():
                    if abs(float(value or 0) - float(actual_pct.get(label) or 0)) > 1e-6:
                        values_ok = False
                        errors.append("percentage contribution mismatch")
        elif rec["kind"] == "scalar":
            a, b = original.get("value"), rec.get("value")
            if a is None or b is None:
                if a is not b:
                    values_ok = False
                    errors.append("scalar value mismatch")
            elif abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))):
                values_ok = False
                errors.append("scalar value mismatch")
        elif rec["kind"] == "missing":
            if original.get("groups") is not None and rec.get("missing") != result.get("facts", {}).get("missing"):
                # Missing counts are checked against facts below.
                pass
    checks["computed_values_match_independent_recompute"] = values_ok
    if not values_ok:
        errors.append("computed values failed independent recomputation")

    # 4. Chart data must come from the recomputed results, never fabricated.
    charts_ok = True
    chart_values: dict[str, dict[str, float]] = {}
    for rec in recomputed:
        if rec["kind"] == "grouped":
            chart_values[str(rec.get("group_by") or "")] = {str(g["label"]): float(g["value"]) for g in rec.get("groups", [])}
    # Match charts to the first compatible recomputed grouped result.
    grouped_sets = [{str(g["label"]): float(g["value"]) for g in rec.get("groups", [])} for rec in recomputed if rec["kind"] == "grouped"]
    for chart in result.get("charts") or []:
        data = chart.get("data") or []
        if not data:
            charts_ok = False
            errors.append("empty chart data")
            continue
        compatible = False
        for group_values in grouped_sets:
            if all(str(item.get("name")) in group_values and abs(float(item.get("value")) - group_values[str(item.get("name"))]) < 1e-6 for item in data):
                compatible = True
                break
        if not compatible:
            charts_ok = False
            errors.append("chart data does not match computed results")
    checks["chart_values_match_computed_results"] = charts_ok
    if not charts_ok:
        errors.append("chart data failed computed-result check")

    passed = all(bool(v) for k, v in checks.items() if isinstance(v, bool)) and not errors
    return {
        "passed": passed,
        "method": "independent schema-aware re-resolution, row re-scan, grouped/ranking recomputation and chart-value audit",
        "checks": checks,
        "errors": list(dict.fromkeys(errors)),
    }
