from backend.app.presentation import incomplete, task_tokens
from backend.app import evidence, storage


def test_completeness():
    assert incomplete('A useful answer.', 'MAX_TOKENS')
    assert incomplete(r'Formula: \[x^2')
    assert incomplete('| A | B |\n| --- | --- |\n| one |')
    assert incomplete('First do this and')
    assert incomplete('```python\nprint(1)')
    assert not incomplete('## Results\n\n| A | B |\n| --- | --- |\n| one | two |\n\nFinal answer: 2.')
    assert not incomplete('Use `\\[` literally.')


def test_output_allocation_respects_cap():
    assert task_tokens('Explain each step and verify', 4096) == 3072
    assert task_tokens('Explain each step', 400) == 400
    assert task_tokens('What is a tree?', 4096) == 1024


def test_text_citations_have_no_invented_page():
    doc = storage.ingest('handbook.txt', [(1, 'Annual leave is 29 days per year.')])
    hits = storage.retrieve('annual leave', [doc])
    assert hits
    assert all('p. 1' not in h['citation'] for h in hits)
    result = evidence.evidence_answer('How many days annual leave?', hits, [doc])
    assert evidence.verify_grounding(result['answer'], hits)['passed']
    assert not evidence.verify_grounding('29 days [invented.txt]', hits)['passed']


def test_missing_document_answer_is_supported_and_concise():
    result = evidence.evidence_answer('annual leave', [], [])
    assert result['answer'] == 'The uploaded document does not contain this information.'
    assert evidence.verify_grounding(result['answer'], [])['passed']


def test_unclosed_formatting():
    assert incomplete('**Final answer: 42')
    assert not incomplete('**Final answer:** 42')


def test_chart_numbers_remain_verified():
    chart = evidence.chart_compute({'items': [
        {'label': 'A', 'value': 120}, {'label': 'B', 'value': 180},
        {'label': 'C', 'value': 90}, {'label': 'D', 'value': 210}], 'unit': 'units'}, 'Analyze sales')
    assert chart['facts']['total'] == 600
    assert chart['facts']['difference_highest_lowest'] == 120
    assert evidence.verify_chart(chart)['passed']
