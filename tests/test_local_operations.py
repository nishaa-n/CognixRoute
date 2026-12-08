import pytest
from backend.app import local_operations as local, mathtools, intent
from backend.app.execution import Execution
from backend.app.schemas import Request

@pytest.mark.parametrize('prompt,value',[
 ('How many days between 2024-02-28 and 2024-03-01?',2),
 ('How many hours between 2026-01-01T12:00+05:30 and 2026-01-01T08:00Z?',1.5),
 ('What date is 3 days after 2024-02-28?','2024-03-02'),
 ('What date is 1 day before 2026-01-01?','2025-12-31'),
 ('What day of the week is 2026-12-06?','Sunday'),
 ('Count words: one  two\nthree',3),
 ('Count characters: café 🧠',6),
 ('Count lines: a\nb\n',2),
 ('Sort lines: zebra\napple','apple\nzebra'),
 ('Remove duplicate lines: b\na\nb','b\na'),
 ('Uppercase: Straße','STRASSE'),
 ('Lowercase: ΟΣ','ος'),
])
@pytest.mark.asyncio
async def test_local_execution_without_any_model(prompt,value,monkeypatch):
 async def forbidden(*args,**kwargs):raise AssertionError('A deterministic request invoked a model')
 monkeypatch.setattr(Execution,'call_model',forbidden)
 e=Execution(Request(prompt=prompt,provider_mode='HYBRID_FREE'))
 await e.run()
 assert e.trace['status']=='completed', e.trace.get('error')
 assert e.trace['model_calls']==0 and e.trace['tool_calls']==1
 assert e.trace['verification']['status']=='deterministically_verified'
 operation=intent.classify(prompt)['operation']
 assert mathtools.HANDLERS[operation][0](prompt)['value']==value
 assert not any(n['kind']=='model' for p in e.trace['plans'] for n in p['nodes'])

@pytest.mark.parametrize('prompt',[
 'How many days between 03/04/2026 and 04/05/2026?',
 'What date is 2 days after 2026-02-30?',
 'How many hours between 2026-01-01 and 2026-01-02?',
 'How many hours between 2026-01-01T12:00 and 2026-01-01T15:00Z?',
 'Count words in my file',
])
@pytest.mark.asyncio
async def test_ambiguous_inputs_ask_locally(prompt):
 e=Execution(Request(prompt=prompt));await e.run()
 assert e.trace['status']=='needs_clarification'
 assert e.trace['model_calls']==0


def test_no_code_execution_and_tamper_detection():
 r=local.text('Uppercase: __import__("os").system("no")')
 assert '__IMPORT__' in r['value'] and local.verify_text(r)['passed']
 r['value']='WRONG';assert not local.verify_text(r)['passed']
 r=local.calendar('How many days between 2024-01-01 and 2024-01-02?')
 r['value']=3;assert not local.verify_calendar(r)['passed']


def test_payload_requires_explicit_processing_request():
 assert local.identify('Explain how uppercase and lowercase work in Python') is None

@pytest.mark.parametrize('profile',['auto','economy','speed','accuracy','custom'])
def test_profiles_preserve_zero_model_local_path(profile):
 from backend.app import routing
 r=Request(prompt='Count words: hello world',profile=profile,budget={'model_calls':0})
 plan,_=routing.plan(r,intent.classify(r.prompt))
 assert plan.model_calls==0 and plan.tool_calls==1
 assert plan.family=='local'


def test_complex_programming_constraints_require_advanced_when_available():
 from backend.app import routing
 prompt='Design and implement a distributed transaction coordinator in Python. Analyze race conditions, prove deadlock freedom and justify crash recovery.'
 a=intent.classify(prompt)
 assert a['intent']=='coding' and a['complexity']=='complex'
 r=Request(prompt=prompt,mode='sandbox')
 plan,_=routing.plan(r,a)
 assert any(n.model=='sandbox-advanced' for n in plan.nodes)
 assert all(n.model!='sandbox-light' for n in plan.nodes)


@pytest.mark.asyncio
async def test_fractional_timestamp_not_silently_truncated():
 e=Execution(Request(prompt='How many seconds between 2026-01-01T00:00:00.5Z and 2026-01-01T00:00:01Z?'))
 await e.run()
 assert e.trace['status']=='needs_clarification' and e.trace['model_calls']==0


@pytest.mark.asyncio
async def test_undefined_result_has_no_invented_probability():
 e=Execution(Request(prompt='Divide 50 by zero.'));await e.run()
 assert e.trace['status']=='completed' and e.trace['confidence']['score'] is None
 assert e.trace['confidence']['verified'] and not e.trace['confidence']['calibrated']

@pytest.mark.asyncio
async def test_budget_stop_retains_generated_text_without_verifying(monkeypatch):
 from backend.app.execution import StopExecution
 from backend.app import routing
 original=Execution._dispatch
 async def dispatch(self,node,out):
  if node.operation=='synthesize':return {'text':'Generated implementation draft.','finish_reason':'STOP','model':node.model}
  if node.operation=='verify_model':raise StopExecution('deadline reached')
  return await original(self,node,out)
 monkeypatch.setattr(Execution,'_dispatch',dispatch)
 e=Execution(Request(prompt='Explain TCP and UDP.',mode='sandbox',candidate='llm:advanced+verify'))
 await e.run()
 assert e.trace['status']=='stopped'
 assert e.trace['answer']=='Generated implementation draft.'
 assert e.trace['confidence']['score'] is None
 assert not e.trace['confidence']['verified'] and not e.trace['confidence']['meets_requirement']
 assert e.trace['verification']['status']=='unverified'
 assert any('did not finish' in check for check in e.trace['verification']['checks'])
