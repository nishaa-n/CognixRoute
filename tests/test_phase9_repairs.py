"""Phase 9 unseen regression tests for deterministic verification faithfulness,
missing-input clarification routing, typo tolerance, and physics/audio classification.
"""

from __future__ import annotations

import pytest

from backend.app import execution, intent, mathtools
from backend.app.schemas import Request


@pytest.mark.parametrize(
    "prompt,expected_expr,expected_val",
    [
        (
            "A warehouse has 14 crates of 25 bulbs. Remove 19 defective bulbs, then add 7 replacements. How many bulbs?",
            "(14 * 25) - 19 + 7",
            338,
        ),
        (
            "A bakery starts with 12 boxes of 6 muffins, sells 15, and receives 9 more. How many are left?",
            "(12 * 6) - 15 + 9",
            66,
        ),
        (
            "A store opens with 80 notebooks, sells 24, and receives 11. How many remain?",
            "80 - 24 + 11",
            67,
        ),
    ],
)
def test_unseen_multiplicative_inventory_and_operand_faithfulness(prompt, expected_expr, expected_val):
    res = mathtools.run("arithmetic", prompt)
    assert res["expression"] == expected_expr
    assert res["value"] == expected_val
    assert res["verification"]["passed"] is True


def test_incomplete_expression_drops_operand_and_fails_verification():
    bad = {
        "operation": "arithmetic",
        "expression": "14 - 19 + 7",
        "value": 2,
        "source_prompt": "A warehouse has 14 crates of 25 bulbs. Remove 19 defective bulbs, then add 7 replacements. How many bulbs?",
    }
    v = mathtools.verify_arithmetic(bad)
    assert v["passed"] is False
    assert "faithfulness" in v["method"]


@pytest.mark.parametrize(
    "prompt",
    [
        "Buy 4 notebooks at INR 12 each, add INR 3 shipping, and pay from INR 60. Find total and change.",
        "How many whole vans are needed if 23 students travel 6 per van?",
        "Calculate interest at 6% for four years.",
    ],
)
def test_multi_output_ceiling_and_vague_interest_rejected_from_single_scalar_arithmetic(prompt):
    with pytest.raises(mathtools.ParseError):
        mathtools.arithmetic_expression(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "Summarize the findings from my missing report number 8.",
        "Describe what appears in photo 12? No photo is attached.",
        "Transcribe voice memo 7; I have not attached it.",
        "Continue the draft from message 4; no earlier message is supplied.",
        "Convert 45 to centimeters.",
        "Calculate interest at 6% for four years.",
    ],
)
@pytest.mark.asyncio
async def test_unseen_missing_inputs_clarify_with_zero_model_calls(prompt, monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError("Missing-input clarification must never invoke an LLM")

    monkeypatch.setattr(execution.Execution, "call_model", forbidden)
    ex = execution.Execution(Request(prompt=prompt, provider_mode="LOCAL_ONLY"))
    await ex.run()
    assert ex.trace["status"] == "needs_clarification"
    assert ex.trace["model_calls"] == 0


@pytest.mark.asyncio
async def test_unseen_zero_division_with_typo_runs_deterministically(monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError("Zero division should run deterministically without LLM calls")

    monkeypatch.setattr(execution.Execution, "call_model", forbidden)
    ex = execution.Execution(Request(prompt="Could you work this out? Calcluate 9 divided by zero.", provider_mode="LOCAL_ONLY"))
    await ex.run()
    assert ex.trace["status"] == "completed"
    assert ex.trace["verification"]["status"] == "deterministically_verified"
    assert "undefined" in ex.trace["answer"].lower()
    assert ex.trace["model_calls"] == 0


@pytest.mark.parametrize(
    "prompt",
    [
        "Identify the SI unit of alternating current.",
        "What is the ocean current known as the Gulf Stream?",
        "State the formula relating electric current, voltage, and resistance.",
    ],
)
def test_physical_current_phrases_not_misclassified_as_unsupported_current(prompt):
    a = intent.classify(prompt)
    assert a["intent"] != "unsupported_current"


def test_audio_captions_and_spoken_text_route_to_audio_transcription():
    a = intent.classify(
        "Create captions from memo.wav; give the spoken text only.",
        attachments=[{"mime": "audio/wav", "name": "memo.wav"}],
    )
    assert a["intent"] == "audio_transcription"
