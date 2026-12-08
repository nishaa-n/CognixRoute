"""Real deterministic computations; these tests never contact a provider."""
from fractions import Fraction
import pytest
from backend.app import intent, mathtools
from backend.app.execution import Execution
from backend.app.schemas import Request, Budget

PROMPT = 'Three independent servers each have a 10% probability of failure. Calculate the probability that at least two servers fail. Explain each step and verify the result.'

@pytest.mark.parametrize('prompt,expected', [
    (PROMPT, Fraction(7,250)),
    ('Calculate the probability that at least two out of three independent servers fail when each has a 10% failure probability.', Fraction(7,250)),
    ('For a binomial variable n=8 and p=0.3, find exactly 2 successes.', Fraction(7411887,25000000)),
    ('There are 4 independent tests each with 50% chance of success. Find at most 1 success.', Fraction(5,16)),
    ('There are 3 independent servers with a 0% failure probability each. Find at least 1 failure.', Fraction(0)),
    ('There are 3 independent servers with a 100% failure probability each. Find exactly 3 failures.', Fraction(1)),
    ('There are 3 independent servers with a 10% failure probability each. Find more than 3 failures.', Fraction(0)),
])
def test_exact_probabilities(prompt,expected):
    result = mathtools.binomial_probability(prompt)
    assert Fraction(result['exact_probability']) == expected
    assert mathtools.verify_binomial(result)['passed']
    result['value'] += .1
    assert not mathtools.verify_binomial(result)['passed']

@pytest.mark.parametrize('prompt', [
    'Three correlated servers each have a 10% failure probability; find at least two failures.',
    'Three independent servers have 10% and 20% failure rates; find at least two failures.',
    'For binomial n=100000 and p=0.3 find exactly 2 successes.',
    'Three independent servers fail. Find at least two failures.',
])
def test_unsupported_or_incomplete_is_not_guessed(prompt):
    with pytest.raises((mathtools.ParseError,mathtools.MathDomainError)):
        mathtools.binomial_probability(prompt)

async def test_real_offline_execution():
    req = Request(prompt=PROMPT,mode='live',budget=Budget(model_calls=0))
    execution = Execution(req)
    await execution.run()
    t=execution.trace
    assert t['status']=='completed',t.get('termination')
    assert '2.8%' in t['answer'] and r'\binom' in t['answer']
    assert t['provider_attempts']==0 and t['model_calls']==0 and t['tool_calls']==1
    assert t['cost']==0
    assert t['verification']['status']=='deterministically_verified'
    assert intent.classify(PROMPT)['group']=='deterministic'

@pytest.mark.parametrize('prompt,expected', [
    ('3 independent servers have a 10% failure probability each. Find exactly 2 successes.', Fraction(243,1000)),
    ('3 independent tests each have 10% success. Find exactly 2 failures.', Fraction(243,1000)),
])
def test_success_failure_complement(prompt,expected):
    result=mathtools.binomial_probability(prompt)
    assert Fraction(result['exact_probability'])==expected
    assert mathtools.verify_binomial(result)['passed']


def test_very_small_nonzero_probabilities_are_not_displayed_as_zero():
    result=mathtools.binomial_probability('For binomial n=20 and p=0.1 find exactly 20 successes.')
    assert result['value']>0 and result['formatted']!='0%'
