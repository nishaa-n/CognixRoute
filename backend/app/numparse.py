"""Natural-language number normalisation shared by every deterministic tool.

Handles currency symbols, Indian/international digit grouping, scale words
(thousand, lakh, crore, million, k), numbers written in words and Unicode
operators. Pure functions, no eval.
"""

import re

UNITS_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALE_WORDS = {
    "hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
    "lac": 100_000, "lacs": 100_000, "crore": 10_000_000, "crores": 10_000_000,
    "million": 1_000_000, "millions": 1_000_000, "billion": 1_000_000_000,
}
ORDINAL_FRACTIONS = {"half": 0.5, "quarter": 0.25}
CURRENCY = {
    "₹": "INR", "rs.": "INR", "rs": "INR", "inr": "INR", "rupees": "INR", "rupee": "INR",
    "$": "USD", "usd": "USD", "dollars": "USD", "dollar": "USD",
    "€": "EUR", "eur": "EUR", "euros": "EUR", "euro": "EUR",
    "£": "GBP", "gbp": "GBP", "pounds": "GBP",
}
CURRENCY_SYMBOL = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}

UNICODE_OPS = {
    "×": "*", "✕": "*", "⋅": "*", "·": "*", "∗": "*", "÷": "/", "∕": "/",
    "−": "-", "–": "-", "—": "-", "＋": "+", "^": "**", "²": "**2", "³": "**3",
    "√": "sqrt", "π": "pi",
}

_WORD_NUM_RE = None


def _word_number_regex():
    global _WORD_NUM_RE
    if _WORD_NUM_RE is None:
        words = list(UNITS_WORDS) + list(TENS_WORDS) + [
            "hundred", "thousand", "lakh", "lakhs", "lac", "crore", "crores",
            "million", "billion",
        ]
        alt = "|".join(sorted(words, key=len, reverse=True))
        _WORD_NUM_RE = re.compile(
            r"\b(?:(?:" + alt + r")(?:[\s-]+(?:and[\s-]+)?(?=(?:" + alt + r")\b))?)+\b",
            re.I,
        )
    return _WORD_NUM_RE


def words_to_number(phrase):
    """'two thousand five hundred' -> 2500; returns None when not a number."""
    tokens = [t for t in re.split(r"[\s-]+", phrase.lower()) if t and t != "and"]
    if not tokens:
        return None
    total, current = 0, 0
    seen = False
    for t in tokens:
        if t in UNITS_WORDS:
            current += UNITS_WORDS[t]
        elif t in TENS_WORDS:
            current += TENS_WORDS[t]
        elif t == "hundred":
            current = (current or 1) * 100
        elif t in SCALE_WORDS:
            total += (current or 1) * SCALE_WORDS[t]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def replace_number_words(text):
    """Replace spelled-out numbers with digits, leaving other words intact."""

    def sub(m):
        value = words_to_number(m.group(0))
        return str(value) if value is not None else m.group(0)

    return _word_number_regex().sub(sub, text)


def normalise_digits(text):
    """Remove digit-group commas (1,00,000 / 2,500) and apply scale suffixes."""
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b|\d{2,3},|\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d)_(?=\d)", "", text)

    def scale(m):
        value = float(m.group(1))
        word = m.group(2).lower()
        mult = {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5,
                "lacs": 1e5, "crore": 1e7, "crores": 1e7, "million": 1e6,
                "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}[word]
        return fmt_plain(value * mult)

    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*(thousand|lakhs?|lacs?|crores?|million|mn|billion|bn)\b",
        scale, text, flags=re.I,
    )
    text = re.sub(r"(\d+(?:\.\d+)?)(k)\b", scale, text)  # '50k' only: never '0 K' (kelvin)
    return text


def normalise(text):
    for k, v in UNICODE_OPS.items():
        text = text.replace(k, v)
    text = normalise_digits(text)  # digits + scale words first ('2.5 lakh'), then spelled-out numbers
    text = replace_number_words(text)
    return normalise_digits(text)


def detect_currency(text):
    low = text.lower()
    for token, code in CURRENCY.items():
        if token in ("$", "₹", "€", "£"):
            if token in text:
                return code
        elif re.search(r"(?<![a-z])" + re.escape(token) + r"(?![a-z])", low):
            return code
    return None


NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def numbers(text):
    return [float(x) for x in re.findall(r"(?<![\w.])" + NUM, text)]


def fmt_plain(v):
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    return repr(round(v, 12)) if isinstance(v, float) else str(v)


def fmt(v, decimals=2, currency=None, grouping="intl"):
    """Human formatting; Indian grouping for INR (73,466.40 / 1,00,000)."""
    if v is None:
        return "—"
    neg = v < 0
    v = abs(v)
    if isinstance(v, float) and not v.is_integer():
        s = f"{v:.{decimals}f}"
        if not currency:
            s = s.rstrip("0").rstrip(".")
    elif isinstance(v, float) and abs(v) >= 1e15:
        s = f"{v:.6g}"
    else:
        s = str(int(v))
        if decimals and currency:
            s += "." + "0" * decimals
    if "e" not in s:
        whole, _, frac = s.partition(".")
        if currency == "INR" or grouping == "indian":
            if len(whole) > 3:
                head, tail = whole[:-3], whole[-3:]
                head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
                whole = head + "," + tail
        else:
            whole = f"{int(whole):,}"
        s = whole + ("." + frac if frac else "")
    sym = CURRENCY_SYMBOL.get(currency, "")
    return ("-" if neg else "") + sym + s


def clean_number(v, digits=10):
    """Round float noise (0.1+0.2) without hiding meaningful precision."""
    if isinstance(v, float):
        r = round(v, digits)
        if r.is_integer() and abs(r) < 1e15:
            return int(r)
        return r
    return v
