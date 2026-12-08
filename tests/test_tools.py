"""Deterministic tool regression tests (no network, no models)."""

import pytest

from backend.app import mathtools as M, tools, units as U


@pytest.mark.parametrize("prompt,expected", [
    ("Calculate 12*13.", 156), ("Calculate 240/8+15.", 45), ("Calculate (25+15)*4.", 160),
    ("Calculate seven squared plus three cubed.", 76), ("Calculate the square root of 144.", 12),
    ("What is 3.75 × 16 − 12 ÷ 4?", 57), ("what's twelve times twelve", 144), ("-3 + -4 * 2", -11),
    ("2.5e3 * 4", 10000), ("Multiply 1,245 by 36", 44820), ("Subtract 8 from 20", 12), ("log of 1000", 3),
    ("sin(30 degrees)", 0.5), ("What is 2 to the power of 12 minus 96?", 4000), ("factorial of 5", 120),
])
def test_arithmetic(prompt, expected):
    r = M.run("arithmetic", prompt)
    assert r["value"] == pytest.approx(expected, abs=1e-9)
    assert r["verification"]["passed"]


def test_percentage():
    assert M.run("percentage", "What is 15% of 2,500?")["value"] == 375
    assert M.run("percentage", "what percent of 200 is 50?")["value"] == 25


def test_divide_by_zero_is_clear_error():
    with pytest.raises(M.MathDomainError, match="undefined"):
        M.run("arithmetic", "Divide 50 by zero.")


@pytest.mark.parametrize("expr", ['__import__("os")', "2**100000", "[1][0]", "open('x')", "().__class__", "lambda: 1", "10**400"])
def test_no_arbitrary_code(expr):
    with pytest.raises((M.ParseError, M.MathDomainError)):
        M.safe_eval(expr)


def test_compound_interest_reference_case():
    r = M.run("compound_interest", "Calculate the compound interest on ₹50,000 at an annual interest rate of 8% for five years, compounded annually.")
    p = r["params"]
    assert (p["principal"], p["rate_percent"], p["years"], p["n"]) == (50000, 8, 5, 1)
    assert r["amount"] == 73466.40 and r["value"] == 23466.40
    assert r["verification"]["passed"]


@pytest.mark.parametrize("prompt,amount", [
    ("Compound interest on Rs 1,00,000 at 6% compounded monthly for 3 years", 119668.05),
    ("If I invest $10,000 at 5.5 percent compounded quarterly for 4 years what is the compound interest", 12442.11),
    ("compound interest on fifty thousand rupees at eight percent for two years compounded annually", 58320.00),
    ("CI for 20000 at rate 0.07 for 3 years compounded semi-annually", 24585.11),
    ("What will ₹2.5 lakh grow to at 9.25% compounded daily over 18 months?", 287204.17),
])
def test_compound_variants(prompt, amount):
    r = M.run("compound_interest", prompt)
    assert r["amount"] == pytest.approx(amount, abs=0.02)
    assert r["verification"]["passed"]


def test_compound_missing_fields():
    with pytest.raises(M.MissingInfo) as e:
        M.run("compound_interest", "Compound interest on ₹50,000 for 5 years")
    assert e.value.missing == ["annual interest rate"]
    with pytest.raises(M.MissingInfo) as e:
        M.run("compound_interest", "compound interest on 5000 at 8%")
    assert e.value.missing == ["duration"]


def test_other_finance():
    assert M.run("simple_interest", "simple interest on 12000 at 7% for 3 years")["value"] == 2520
    assert M.run("loan_emi", "EMI for a loan of ₹5,00,000 at 9% for 5 years")["value"] == pytest.approx(10379.18, abs=0.01)
    assert M.run("discount", "20% discount on ₹1,500")["value"] == 1200
    assert M.run("percent_change", "percentage change from 80 to 100")["value"] == 25
    assert M.run("profit_loss", "cost price 500 selling price 650")["value"] == 150


def test_statistics_sample_vs_population():
    r = M.run("statistics", "standard deviation and mean of 2, 4, 4, 4, 5, 5, 7, 9")
    assert r["results"]["mean"] == 5 and r["results"]["stdev_population"] == 2
    assert r["results"]["stdev_sample"] == pytest.approx(2.13809, abs=1e-5)
    assert r["verification"]["passed"]


def test_algebra():
    assert M.run("algebra", "Solve 2x + 3 = 11")["roots"] == [4]
    assert M.run("algebra", "solve x^2 - 5x + 6 = 0")["roots"] == [2, 3]


@pytest.mark.parametrize("prompt,value,unit", [
    ("Convert 5 km to m", 5000, "m"), ("Convert 2.5 kg to grams", 2500, "g"), ("Convert 25°C to Fahrenheit", 77, "°F"),
    ("Convert 72 km/h to m/s", 20, "m/s"), ("Convert 3 hours to minutes", 180, "min"), ("how many centimeters are in 5 feet", 152.4, "cm"),
    ("1 GiB to MiB", 1024, "MiB"), ("1 GB to MB", 1000, "MB"), ("0 K to celsius", -273.15, "°C"), ("1 kWh in joules", 3.6e6, "J"),
])
def test_units(prompt, value, unit):
    r = U.run(prompt)
    assert r["value"] == pytest.approx(value) and r["unit"] == unit
    assert U.verify(r)["passed"]


def test_units_reject_incompatible_and_currency():
    with pytest.raises(U.ConversionError, match="Incompatible"):
        U.run("convert 5 kg to meters")
    with pytest.raises(U.ConversionError, match="exchange-rate"):
        U.run("convert 10 USD to INR")


def test_csv_answers():
    text = open("datasets/samples/sample_sales.csv").read()
    st = tools.csv_stats(text)
    assert st["rows"] == 5 and st["columns"]["Sales"]["sum"] == 90000 and st["columns"]["Sales"]["mean"] == 18000
    a = tools.csv_answer("Which month has the highest sales and what is the lowest?", text)
    assert a["facts"]["max_label"] == "May" and a["facts"]["max"] == 24000 and a["facts"]["min"] == 12000
    assert tools.verify_csv(a, text)["passed"]


def test_csv_malformed():
    with pytest.raises(ValueError):
        tools.parse_csv("a,b\n1,2,3\n")
    with pytest.raises(ValueError):
        tools.parse_csv("")


def test_metadata():
    png = open("datasets/samples/sample_chart.png", "rb").read()
    m = tools.metadata("c.png", "image/png", png)
    assert m["width"] == 720 and m["height"] == 480
    pdf = open("datasets/samples/sample_company_policy.pdf", "rb").read()
    assert tools.metadata("p.pdf", "application/pdf", pdf)["pages"] == 2
    assert "error" in tools.metadata("bad.pdf", "application/pdf", b"%PDF-broken")


def test_functional_self_test():
    assert all(tools.functional_self_test().values())


def test_algebra_with_leading_words():
    assert M.run("algebra", "Find x if 2x + 4 = 10")["roots"] == [3]
    assert M.run("algebra", "What is the value of the variable in 5y - 7 = 18?")["roots"] == [5]
