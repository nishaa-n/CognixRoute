"""Generalisation: hand-written prompts that are not in the classifier training data."""

import pytest

from backend.app import intent
from backend.app.execution import Execution
from backend.app.schemas import Request


@pytest.mark.parametrize("prompt,needle", [
    ("yo whats 17 times 23", "391"), ("how much is 1,250 divided by 25 plus 3", "53"), ("compute the cube root of 343", "7"),
    ("Change 180 pounds into kilograms", "81.646627"), ("how many seconds are in 2.5 hours", "9,000"),
    ("give me the median of 9 2 7 4 5", "5"), ("find 12.5 percent of 840", "105"), ("solve 7y + 2 = 30", "y = 4"),
    ("simple interest for ₹30,000 at 6% for 4 years", "₹7,200.00"),
    ("What's the EMI on a ₹12 lakh home loan at 8.5% for 20 years?", "₹10,413.88"),
    ("interest compounded quarterly on $8,000 at 4% over 6 years?", "$2,157.88"),
])
async def test_unseen_deterministic_prompts(prompt, needle):
    e = Execution(Request(prompt=prompt, mode="live"))
    await e.run()
    assert e.trace["status"] == "completed", e.trace["termination"]
    assert needle in e.trace["answer"]
    assert e.trace["provider_attempts"] == 0


@pytest.mark.parametrize("prompt,expected", [
    ("Who was the first person to walk on the Moon?", "factual"),
    ("Can you put this sentence into German: the invoice is overdue", "translation"),
    ("My Flask app throws a 500 error when posting JSON; how do I debug it in Python?", "coding"),
    ("thanks a lot, bye!", "conversation"), ("What's the Sensex at right now?", "unsupported_current"), ("fix that", "ambiguous"),
])
def test_unseen_language_intents(prompt, expected):
    assert intent.classify(prompt)["intent"] == expected
