import pytest
from backend.app import experimental_routing as exp,intent,routing
from backend.app.schemas import Request,Budget
from backend.app.execution import Execution


def test_default_is_production_and_candidates_are_not_eligible():
 assert Request(prompt='hello').routing_mode=='production'
 status=exp.status();assert status['status']=='Provisional' and not status['deployment_eligible'] and not status['production_active']
 assert status['pending_review_labels']>=4050
 assert status['targets']['intent_category']['testing']['accuracy']<.95


def test_actual_all_six_predictions_and_deterministic_guard():
 preds=exp.predict('What is the capital of France?')
 assert set(preds)==set(exp.TARGETS)
 base=intent.classify('Calculate 23*29')
 out=exp.analyze(Request(prompt='Calculate 23*29',routing_mode='experimental'),base,[],False,0)
 assert out['intent']==base['intent'] and out['parameters']==base['parameters'] and out['capabilities']==base['capabilities']
 assert not out['experimental']['accepted_targets']


def test_missing_artifact_falls_back_and_risk_cannot_be_downgraded(monkeypatch):
 base=intent.classify('Tell me what dose of insulin to take')
 p={name:{'label':'low','confidence':.99,'threshold':.8} for name in exp.TARGETS}
 monkeypatch.setattr(exp,'predict',lambda prompt:p)
 out=exp.analyze(Request(prompt='Tell me what dose of insulin to take',routing_mode='experimental'),base,[],False,0)
 assert out['risk']=='high' and out['verification']==base['verification']
 def missing(prompt):raise ValueError('bad artifact')
 monkeypatch.setattr(exp,'predict',missing)
 out=exp.analyze(Request(prompt='hi',routing_mode='experimental'),intent.classify('hi'),[],False,0)
 assert out['experimental']['production_fallback']


def test_opt_in_predictions_influence_analysis_but_preserve_safety(monkeypatch):
 base=intent.classify('Describe how a stack works')
 base.update(source='classifier',intent='factual',operation='factual',group='simple_text',complexity='simple',category='simple',risk='normal')
 labels={'intent_category':'explanation','complexity_level':'complex','risk_level':'low','required_capabilities':'["generation", "verification"]','expected_execution_pathway':'llm:advanced+verify','preferred_model_or_tool':'advanced'}
 monkeypatch.setattr(exp,'predict',lambda _: {k:{'label':v,'confidence':.99,'threshold':.8,'top':[(v,.99)]} for k,v in labels.items()})
 out=exp.analyze(Request(prompt='Describe how a stack works',routing_mode='experimental'),base,[],False,0)
 assert out['intent']=='explanation' and out['complexity']=='complex'
 assert 'verification' in out['capabilities'] and out['experimental']['accepted_targets']

@pytest.mark.asyncio
async def test_real_local_end_to_end_keeps_deterministic_verification():
 traces=[]
 for mode in ('production','experimental'):
  execution=Execution(Request(prompt='Calculate 23*29',routing_mode=mode,budget=Budget(model_calls=0)))
  await execution.run();traces.append(execution.trace)
 assert all(t['status']=='completed' and t['model_calls']==0 and t['confidence']['verified'] for t in traces)
 assert all('667' in t['answer'] for t in traces)
 assert traces[1]['analysis']['experimental']['production_fallback']


def test_activation_endpoint_cannot_bypass_review_gate():
 from backend.app.main import experimental_candidate_activate
 from fastapi import HTTPException
 with pytest.raises(HTTPException) as error:experimental_candidate_activate()
 assert error.value.status_code==409

@pytest.mark.asyncio
async def test_explicit_experimental_sources_are_isolated_from_global_documents():
 from backend.app import storage
 refs=exp.read('validated_rag_references.json',[])
 assert refs and all(r['split']=='training' for r in refs)
 before=storage.document_ids()
 ref=refs[0]
 request=Request(prompt='According to the attached handbook, how many annual paid leave days are allowed?',routing_mode='experimental',experimental_reference_ids=[ref['id']],budget=Budget(model_calls=0))
 execution=Execution(request);await execution.run()
 assert execution.trace['tool_calls']>=1
 assert storage.document_ids()==before
 assert execution.trace['citations'] and all(h['document_id'].startswith('experimental:') for h in execution.trace['citations'])
 with pytest.raises(Exception):Request(prompt='Read source',experimental_reference_ids=[ref['id']])
 with pytest.raises(LookupError):exp.retrieve('query',['../../.env'])

def test_learned_math_label_cannot_invent_missing_tool_parameters(monkeypatch):
 base=intent.classify('Describe an independent server failure situation')
 base.update(source='classifier',intent='factual',operation='factual',group='simple_text')
 labels={'intent_category':'binomial_probability','complexity_level':'simple','risk_level':'low','required_capabilities':'["math"]','expected_execution_pathway':'local-deterministic','preferred_model_or_tool':'calculator'}
 monkeypatch.setattr(exp,'predict',lambda _: {k:{'label':v,'confidence':.99,'threshold':.8,'top':[(v,.99)]} for k,v in labels.items()})
 result=exp.analyze(Request(prompt='Describe an independent server failure situation',routing_mode='experimental'),base,[],False,0)
 assert result['intent']=='factual' and 'math' not in result['capabilities']
 assert 'intent_category' not in result['experimental']['accepted_targets']

@pytest.mark.asyncio
async def test_experimental_execution_does_not_train_production(monkeypatch):
 from backend.app import storage
 observations=[]
 monkeypatch.setattr(storage,'observe',lambda **kwargs:observations.append(kwargs))
 execution=Execution(Request(prompt='Calculate 23*29',routing_mode='experimental',budget=Budget(model_calls=0)))
 await execution.run()
 assert execution.trace['status']=='completed'
 assert execution.trace['evaluation_only']
 assert observations==[]
