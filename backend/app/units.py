"""Dedicated unit-conversion engine. Exact SI factors, affine temperature,
decimal vs binary storage, dimensional compatibility checks. No LLM needed.

Currency is deliberately unsupported: no timestamped exchange-rate source is
configured, so no rate is ever invented.
"""

import math
import re
from fractions import Fraction

from .numparse import normalise, fmt, clean_number, NUM


class ConversionError(ValueError):
    pass


F = Fraction
# canonical key: (dimension, factor to base unit, display, aliases)
_U = [
    # length (metre)
    ("m", "length", F(1), "m", ["m", "meter", "meters", "metre", "metres"]),
    ("km", "length", F(1000), "km", ["km", "kms", "kilometer", "kilometers", "kilometre", "kilometres"]),
    ("cm", "length", F(1, 100), "cm", ["cm", "centimeter", "centimeters", "centimetre", "centimetres"]),
    ("mm", "length", F(1, 1000), "mm", ["mm", "millimeter", "millimeters", "millimetre", "millimetres"]),
    ("um", "length", F(1, 10**6), "µm", ["µm", "um", "micrometer", "micrometers", "micron", "microns"]),
    ("nm", "length", F(1, 10**9), "nm", ["nm", "nanometer", "nanometers", "nanometre", "nanometres"]),
    ("in", "length", F(254, 10000), "in", ["inch", "inches", "in"]),
    ("ft", "length", F(3048, 10000), "ft", ["ft", "foot", "feet"]),
    ("yd", "length", F(9144, 10000), "yd", ["yd", "yard", "yards"]),
    ("mi", "length", F(1609344, 1000), "mi", ["mi", "mile", "miles"]),
    ("nmi", "length", F(1852), "nmi", ["nautical mile", "nautical miles", "nmi"]),
    # mass (kilogram)
    ("kg", "mass", F(1), "kg", ["kg", "kgs", "kilogram", "kilograms", "kilo", "kilos"]),
    ("g", "mass", F(1, 1000), "g", ["g", "gm", "gms", "gram", "grams", "gramme", "grammes"]),
    ("mg", "mass", F(1, 10**6), "mg", ["mg", "milligram", "milligrams"]),
    ("ug", "mass", F(1, 10**9), "µg", ["µg", "ug", "mcg", "microgram", "micrograms"]),
    ("t", "mass", F(1000), "t", ["tonne", "tonnes", "metric ton", "metric tons", "t"]),
    ("lb", "mass", F(45359237, 10**8), "lb", ["lb", "lbs", "pound", "pounds"]),
    ("oz", "mass", F(45359237, 16 * 10**8), "oz", ["oz", "ounce", "ounces"]),
    ("st", "mass", F(45359237 * 14, 10**8), "st", ["stone", "stones"]),
    # time (second)
    ("s", "time", F(1), "s", ["s", "sec", "secs", "second", "seconds"]),
    ("ms", "time", F(1, 1000), "ms", ["ms", "millisecond", "milliseconds"]),
    ("min", "time", F(60), "min", ["min", "mins", "minute", "minutes"]),
    ("h", "time", F(3600), "h", ["h", "hr", "hrs", "hour", "hours"]),
    ("day", "time", F(86400), "days", ["day", "days", "d"]),
    ("week", "time", F(604800), "weeks", ["week", "weeks", "wk", "wks"]),
    ("year", "time", F(31557600), "years", ["year", "years", "yr", "yrs"]),  # Julian year
    # area (m²)
    ("m2", "area", F(1), "m²", ["m2", "m²", "sq m", "square meter", "square meters", "square metre", "square metres", "sqm"]),
    ("km2", "area", F(10**6), "km²", ["km2", "km²", "sq km", "square kilometer", "square kilometers", "square kilometre", "square kilometres"]),
    ("cm2", "area", F(1, 10**4), "cm²", ["cm2", "cm²", "sq cm", "square centimeter", "square centimeters", "square centimetre", "square centimetres"]),
    ("ft2", "area", F(3048**2, 10**8), "ft²", ["ft2", "ft²", "sq ft", "square foot", "square feet", "sqft"]),
    ("in2", "area", F(254**2, 10**8), "in²", ["in2", "in²", "sq in", "square inch", "square inches"]),
    ("ha", "area", F(10**4), "ha", ["ha", "hectare", "hectares"]),
    ("acre", "area", F(40468564224, 10**7), "acres", ["acre", "acres"]),
    # volume (m³)
    ("m3", "volume", F(1), "m³", ["m3", "m³", "cubic meter", "cubic meters", "cubic metre", "cubic metres"]),
    ("l", "volume", F(1, 1000), "L", ["l", "liter", "liters", "litre", "litres", "ltr"]),
    ("ml", "volume", F(1, 10**6), "mL", ["ml", "milliliter", "milliliters", "millilitre", "millilitres"]),
    ("cm3", "volume", F(1, 10**6), "cm³", ["cm3", "cm³", "cc", "cubic centimeter", "cubic centimeters"]),
    ("gal", "volume", F(3785411784, 10**12), "US gal", ["gallon", "gallons", "gal", "us gallon", "us gallons"]),
    ("cup", "volume", F(2365882365, 10**13), "US cups", ["cup", "cups"]),
    ("floz", "volume", F(29573529562, 10**15), "US fl oz", ["fl oz", "fluid ounce", "fluid ounces"]),
    # speed (m/s)
    ("mps", "speed", F(1), "m/s", ["m/s", "mps", "meters per second", "metres per second", "meter per second", "metre per second"]),
    ("kmh", "speed", F(1000, 3600), "km/h", ["km/h", "kmh", "kph", "km/hr", "kmph", "kilometers per hour", "kilometres per hour", "kilometer per hour", "kilometre per hour"]),
    ("mph", "speed", F(1609344, 3600000), "mph", ["mph", "mi/h", "miles per hour", "mile per hour"]),
    ("knot", "speed", F(1852, 3600), "knots", ["knot", "knots", "kn", "kt"]),
    ("fps", "speed", F(3048, 10000), "ft/s", ["ft/s", "fps", "feet per second"]),
    # digital storage (byte); decimal SI and binary IEC prefixes
    ("bit", "data", F(1, 8), "bits", ["bit", "bits"]),
    ("B", "data", F(1), "B", ["B", "byte", "bytes"]),
    ("kB", "data", F(10**3), "kB", ["kB", "KB", "kb", "kilobyte", "kilobytes"]),
    ("MB", "data", F(10**6), "MB", ["MB", "mb", "megabyte", "megabytes"]),
    ("GB", "data", F(10**9), "GB", ["GB", "gb", "gigabyte", "gigabytes"]),
    ("TB", "data", F(10**12), "TB", ["TB", "tb", "terabyte", "terabytes"]),
    ("KiB", "data", F(2**10), "KiB", ["KiB", "kib", "kibibyte", "kibibytes"]),
    ("MiB", "data", F(2**20), "MiB", ["MiB", "mib", "mebibyte", "mebibytes"]),
    ("GiB", "data", F(2**30), "GiB", ["GiB", "gib", "gibibyte", "gibibytes"]),
    ("TiB", "data", F(2**40), "TiB", ["TiB", "tib", "tebibyte", "tebibytes"]),
    ("Kb", "data", F(10**3, 8), "kbit", ["kbit", "kilobit", "kilobits", "Kb"]),
    ("Mb", "data", F(10**6, 8), "Mbit", ["Mbit", "megabit", "megabits", "Mb"]),
    ("Gb", "data", F(10**9, 8), "Gbit", ["Gbit", "gigabit", "gigabits", "Gb"]),
    # energy (joule)
    ("J", "energy", F(1), "J", ["J", "j", "joule", "joules"]),
    ("kJ", "energy", F(1000), "kJ", ["kJ", "kj", "kilojoule", "kilojoules"]),
    ("cal", "energy", F(4184, 1000), "cal", ["cal", "calorie", "calories"]),
    ("kcal", "energy", F(4184), "kcal", ["kcal", "kilocalorie", "kilocalories", "Calories"]),
    ("Wh", "energy", F(3600), "Wh", ["Wh", "wh", "watt hour", "watt hours", "watt-hour", "watt-hours"]),
    ("kWh", "energy", F(3600000), "kWh", ["kWh", "kwh", "kilowatt hour", "kilowatt hours", "kilowatt-hour", "kilowatt-hours"]),
    ("eV", "energy", F(1602176634, 10**28), "eV", ["eV", "ev", "electronvolt", "electronvolts", "electron volt", "electron volts"]),
    # pressure (pascal)
    ("Pa", "pressure", F(1), "Pa", ["Pa", "pa", "pascal", "pascals"]),
    ("kPa", "pressure", F(1000), "kPa", ["kPa", "kpa", "kilopascal", "kilopascals"]),
    ("bar", "pressure", F(100000), "bar", ["bar", "bars"]),
    ("atm", "pressure", F(101325), "atm", ["atm", "atmosphere", "atmospheres"]),
    ("psi", "pressure", F(689475729316836, 10**11), "psi", ["psi"]),
    ("mmHg", "pressure", F(133322387415, 10**9), "mmHg", ["mmhg", "mmHg", "millimeters of mercury"]),
    # power (watt)
    ("W", "power", F(1), "W", ["W", "w", "watt", "watts"]),
    ("kW", "power", F(1000), "kW", ["kW", "kw", "kilowatt", "kilowatts"]),
    ("hp", "power", F(74569987158227022, 10**14), "hp", ["hp", "horsepower"]),
    # temperature (affine; factor unused)
    ("C", "temperature", None, "°C", ["°c", "c", "celsius", "centigrade", "degrees celsius", "degree celsius", "deg c"]),
    ("F", "temperature", None, "°F", ["°f", "f", "fahrenheit", "degrees fahrenheit", "degree fahrenheit", "deg f"]),
    ("K", "temperature", None, "K", ["k", "kelvin", "kelvins"]),
]
UNITS = {key: {"dim": dim, "factor": fac, "display": disp} for key, dim, fac, disp, _ in _U}
_CASE_SENSITIVE = {}
_ALIASES = {}
for key, _, _, _, aliases in _U:
    for a in aliases:
        if a in ("B", "Mb", "Gb", "Kb", "MB", "GB", "TB", "kB", "KB", "MiB", "GiB", "KiB", "TiB", "Calories", "W", "J", "Pa", "mmHg", "eV", "Wh", "kWh", "kJ", "kW", "kPa"):
            _CASE_SENSITIVE[a] = key
        _ALIASES.setdefault(a.lower(), key)
# Lowercase fallbacks with common-usage priority.
_ALIASES.update({"mb": "MB", "gb": "GB", "kb": "kB", "tb": "TB", "b": "B", "w": "W", "j": "J", "c": "C", "f": "F", "k": "K"})

CURRENCY_WORDS = r"(?:₹|\$|€|£|\b(?:usd|inr|eur|gbp|rupees?|dollars?|euros?|pounds sterling|yen|jpy)\b)"


def _alias_pattern():
    alts = sorted(set(list(_ALIASES) + list(_CASE_SENSITIVE)), key=len, reverse=True)
    return "|".join(re.escape(a) for a in alts)


_ALT = _alias_pattern()
_UNIT = rf"(?:degrees?\s+)?(?:°\s*)?(?:{_ALT})"


def resolve(token):
    t = token.strip()
    t = re.sub(r"^(?:degrees?|deg)\s+", "", t, flags=re.I).replace("° ", "°")
    if t in _CASE_SENSITIVE:
        return _CASE_SENSITIVE[t]
    low = t.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    if low.startswith("°") and low[1:] in _ALIASES:
        return _ALIASES[low[1:]]
    raise ConversionError(f"Unknown unit '{token}'")


def to_kelvin(v, u):
    return {"K": v, "C": v + F(27315, 100), "F": (v - 32) * F(5, 9) + F(27315, 100)}[u]


def from_kelvin(v, u):
    return {"K": v, "C": v - F(27315, 100), "F": (v - F(27315, 100)) * F(9, 5) + 32}[u]


def convert(value, source, target):
    if source not in UNITS or target not in UNITS:
        raise ConversionError("Unsupported unit")
    a, b = UNITS[source], UNITS[target]
    if a["dim"] != b["dim"]:
        raise ConversionError(f"Incompatible units: {a['display']} is {a['dim']}, {b['display']} is {b['dim']}")
    v = F(str(value))
    if a["dim"] == "temperature":
        k = to_kelvin(v, source)
        if k < 0:
            raise ConversionError("Temperature below absolute zero")
        out = from_kelvin(k, target)
        formula = {("C", "F"): "°F = °C × 9/5 + 32", ("F", "C"): "°C = (°F − 32) × 5/9",
                   ("C", "K"): "K = °C + 273.15", ("K", "C"): "°C = K − 273.15",
                   ("F", "K"): "K = (°F − 32) × 5/9 + 273.15", ("K", "F"): "°F = (K − 273.15) × 9/5 + 32"}.get((source, target), "identity")
    else:
        out = v * a["factor"] / b["factor"]
        ratio = a["factor"] / b["factor"]
        formula = f"1 {a['display']} = {fmt(clean_number(float(ratio)), 10)} {b['display']}"
    return float(out), formula


PATTERNS = [
    rf"(?P<v>{NUM})\s*(?P<src>{_UNIT})\s*(?:to|in|into|as|=|->|→|equals how many)\s+(?P<dst>{_UNIT})\b",
    rf"how many\s+(?P<dst>{_UNIT})\s+(?:are\s+)?(?:there\s+)?(?:in|per|is|make)\s+(?P<v>{NUM})\s*(?P<src>{_UNIT})\b",
    rf"(?P<v>{NUM})\s*(?P<src>{_UNIT})\s+(?:is|equals|equal to|are)\s+how many\s+(?P<dst>{_UNIT})\b",
    rf"(?:express|convert)\s+(?P<v>{NUM})\s*(?P<src>{_UNIT})\s+(?:in|to|into)\s+(?P<dst>{_UNIT})\b",
]


def parse(prompt):
    s = normalise(prompt)
    s = re.sub(r"(\d)\s*°\s*([CFKcfk])\b", r"\1 °\2", s)
    if re.search(CURRENCY_WORDS + r".*\b(?:to|in|into)\b.*" + CURRENCY_WORDS, s, re.I):
        raise ConversionError("Currency conversion requires a live, timestamped exchange-rate source, which is not configured. No rate is invented.")
    for pat in PATTERNS:
        for m in re.finditer(pat, s, re.I):
            try:
                src, dst = resolve(m["src"]), resolve(m["dst"])
            except ConversionError:
                continue
            return {"value": float(m["v"]), "source": src, "target": dst, "matched": m.group(0)}
    raise ConversionError("No '<value> <unit> to <unit>' conversion found")


def run(prompt):
    p = parse(prompt)
    value, formula = convert(p["value"], p["source"], p["target"])
    value = clean_number(round(value, 10))
    src, dst = UNITS[p["source"]], UNITS[p["target"]]
    shown = fmt(value, 6) if isinstance(value, float) else fmt(value, 0)
    note = []
    if src["dim"] == "data" and ({p["source"], p["target"]} & {"KiB", "MiB", "GiB", "TiB"}) and ({p["source"], p["target"]} & {"kB", "MB", "GB", "TB"}):
        note.append("Mixed decimal (SI, 10³) and binary (IEC, 2¹⁰) storage prefixes")
    if src["dim"] == "time" and "year" in (p["source"], p["target"]):
        note.append("Year = 365.25 days (Julian year)")
    return {
        "operation": "unit_conversion", "dimension": src["dim"], "input_value": clean_number(p["value"]),
        "source": p["source"], "target": p["target"], "value": value, "unit": dst["display"],
        "formatted": f"{shown} {dst['display']}", "formula": formula,
        "steps": [f"Parsed: {fmt(clean_number(p['value']), 6)} {src['display']} → {dst['display']} ({src['dim']})", formula,
                  f"{fmt(clean_number(p['value']), 6)} {src['display']} = {shown} {dst['display']}"] + note,
    }


def verify(result):
    """Round-trip conversion back to the source unit must reproduce the input."""
    back, _ = convert(result["value"], result["target"], result["source"])
    ok = math.isclose(back, float(result["input_value"]), rel_tol=1e-9, abs_tol=1e-9)
    compatible = UNITS[result["source"]]["dim"] == UNITS[result["target"]]["dim"]
    return {"passed": ok and compatible, "method": "dimension check + round-trip conversion", "round_trip": clean_number(round(back, 10))}
