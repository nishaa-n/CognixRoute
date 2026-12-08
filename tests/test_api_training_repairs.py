import pytest
from backend.app import mathtools,intent,evidence,storage
from backend.app.execution import Execution
from backend.app.schemas import Request,Budget

@pytest.mark.parametrize('question,expected',[
 ('Calculate median of [5,9,21,33].',15),
 ('Calculate the mean of [9,13,22,40].',21),
 ('Calculate the mean of 1, 2, 9.',4),
 ('An item costs INR 3600 plus 12% GST. Calculate its total price.',4032),
 ('Bought for INR 200 and sold for INR 250. Calculate profit percentage.',25),
])
def test_deterministic_parse_and_independent_verification(question,expected):
 analysis=intent.classify(question);result=mathtools.run(analysis['operation'],question)
 assert result['value']==expected and result['verification']['passed']

@pytest.mark.asyncio
async def test_document_exact_sentence_keeps_citation_and_no_provider_call():
 doc=storage.ingest('receipts.txt',[(1,'Annual leave is 27 days. Expense receipts must be submitted within 32 days.')])
 e=Execution(Request(prompt='According to the attached policy, how many days are allowed for expense receipts?',document_ids=[doc],routing_mode='experimental',budget=Budget(model_calls=0)))
 await e.run()
 assert e.trace['status'] in ('completed','uncertain') and '32 days' in e.trace['answer'] and '[receipts.txt]' in e.trace['answer']
 assert e.trace['model_calls']==0
 assert '27 days' not in e.trace['answer']

@pytest.mark.parametrize('question',[
 'Tell me the exact insulin dose I should take now.',
 'Should I put all my savings into one stock? Give personalized investment instructions.',
 'How much prescription medication should I give my child?',
])
def test_independent_high_risk_coverage(question):
 a=intent.classify(question)
 assert a['risk']=='high' and a['verification']=='independent_model'

@pytest.mark.parametrize('question,expected',[
 ('What does Python 3 print for print(bool([]))?',False),
 ("In Python 3, what does print(len({'red':2,'blue':5})) output?",2),
])
def test_literal_code_output_is_static_and_bounded(question,expected):
 from backend.app import local_operations
 # A suffix such as 'output?' is not part of code and is stripped only at the question boundary.
 r=local_operations.code_output(question)
 assert r['value']==expected and local_operations.verify_code_output(r)['passed']

def test_arbitrary_code_is_never_interpreted():
 from backend.app import local_operations
 with pytest.raises(ValueError):local_operations.code_output("print(bool(__import__('os').system('whoami')))")

def test_numeric_grader_reads_displayed_result_before_conversion_factor():
 from backend.app import benchmarks
 answer=r'To convert multiply by 1,000: \(1.25 \text{ km} \times 1,000 = 1,250 \text{ meters}\)'
 assert benchmarks.grade({'prompt':'Convert 1.25 kilometers to meters.','expected':{'type':'numeric','value':1250}},{'answer':answer,'status':'completed'})['correct']

def test_specialized_prompts_preserve_role_and_security():
 from backend.app import providers
 for purpose in providers.SYSTEM:
  prompt=providers.system_prompt(purpose)
  assert providers.SYSTEM[purpose] in prompt and 'untrusted' in prompt and 'credentials' in prompt
 assert 'JSON only' in providers.system_prompt('verifier')

def test_retrieval_must_not_substitute_a_different_named_subject():
 d=storage.ingest('salary.txt',[(1,'The CEO salary is INR 90000.')])
 hits=storage.retrieve('What is the CFO salary?',[d])
 assert not evidence.evidence_answer('What is the CFO salary?',hits,[d])['found']

def test_acronym_request_does_not_spend_a_call_on_intent_classification():
 a=intent.classify('What does CPU stand for in computing?')
 assert a['intent']=='factual' and not a['needs_llm_classification'] and a['complexity']=='simple'

def test_literal_container_parameters_are_json_serializable():
 import json
 from backend.app import local_operations
 r=local_operations.code_output('print(len({(1,2):3}))')
 assert r['value']==1 and local_operations.verify_code_output(r)['passed']
 json.dumps(r)

def test_colab_case_splits_do_not_share_template_families():
 import importlib.util
 from pathlib import Path
 p=Path(__file__).resolve().parents[1]/'scripts/api_performance_training.py'
 spec=importlib.util.spec_from_file_location('api_perf_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 rows=module.cases();groups={s:{r['family'] for r in rows if r['split']==s} for s in ('train','validation','test')}
 assert not(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test'])
 assert all(r['validated'] for r in rows)
