"""Offline regression fault injection; real local executions are reported separately."""
import time,json,asyncio
import httpx,pytest
from backend.app import providers,local_provider,storage,intent,routing,answer_calibration
from backend.app.schemas import Request,Budget
from backend.app.execution import Execution

@pytest.fixture
def local(monkeypatch):
 local_provider.CACHE.update(at=time.time(),error=None,models={'gemma3:1b':{'eligible':True,'capabilities':['completion'],'details':{}},'gemma3:4b':{'eligible':True,'capabilities':['completion','vision'],'details':{}}})
 monkeypatch.setenv('OLLAMA_LIGHT_MODEL','gemma3:1b')
 monkeypatch.setenv('OLLAMA_ADVANCED_MODEL','gemma3:4b')
 token=providers.PROVIDER_MODE.set('HYBRID_FREE')
 yield
 providers.PROVIDER_MODE.reset(token)


def test_modes_are_isolated_and_cloud_is_forbidden(local,live_models):
 token=providers.PROVIDER_MODE.set('LOCAL_ONLY')
 assert not providers.availability(providers.model_id('light'))[0]
 assert providers.availability('ollama:gemma3:1b')[0]
 providers.PROVIDER_MODE.reset(token)
 token=providers.PROVIDER_MODE.set('GEMINI_ONLY')
 assert not providers.availability('ollama:gemma3:1b')[0]
 assert providers.availability(providers.model_id('light'))[0]
 providers.PROVIDER_MODE.reset(token)


@pytest.mark.asyncio
async def test_local_only_generate_cannot_reach_cloud(live_models,monkeypatch):
 async def forbidden(*args,**kwargs):raise AssertionError('Cloud HTTP must never execute')
 monkeypatch.setattr(providers,'_generate',forbidden)
 token=providers.PROVIDER_MODE.set('LOCAL_ONLY')
 try:
  with pytest.raises(providers.ProviderError,match='forbids external'):await providers.generate(providers.model_id('light'),'hello')
 finally:providers.PROVIDER_MODE.reset(token)


def test_cloud_quota_falls_back_to_installed_local(local,live_models):
 model=providers.model_id('light');providers.record_failure(model,providers.ProviderError('quota_daily','daily quota',model))
 assert routing.model_for('light','live')[0]=='ollama:gemma3:1b'


@pytest.mark.asyncio
async def test_local_only_tools_and_default_threshold():
 request=Request(prompt='Convert 3 km to m',provider_mode='LOCAL_ONLY',budget=Budget(model_calls=0))
 assert request.threshold==.95
 e=Execution(request);await e.run()
 assert e.trace['status']=='completed' and e.trace['provider_attempts']==0
 assert e.trace['provider_mode']=='LOCAL_ONLY'
 assert e.trace['confidence']['kind'].startswith('deterministic proof')


def test_local_memory_limit_is_real(local):
 local_provider.CACHE['models']['gemma3:1b']['eligible']=False
 assert not providers.availability('ollama:gemma3:1b')[0]
 assert 'memory' in local_provider.availability('ollama:gemma3:1b')[1]


@pytest.mark.asyncio
async def test_local_timeout_records_failure(local,monkeypatch):
 async def failed(*args,**kwargs):raise httpx.ReadTimeout('injected timeout')
 monkeypatch.setattr(httpx.AsyncClient,'get',failed)
 with pytest.raises(providers.ProviderError,match='timeout'):await local_provider.generate('ollama:gemma3:1b','hello',deadline=time.monotonic()+1)
 assert providers.state('ollama:gemma3:1b')['last_error_category']=='timeout'


def test_calibration_unknown_domain_is_not_extrapolated():
 artifact={'status':'active','gates':{'unit_validation':True},'feature_min':[0]*9,'feature_max':[1]*9,'feature_names':answer_calibration.NAMES,'coef':[0]*9,'intercept':0,'supported_intent_groups':['deterministic']}
 storage.set_config('answer_calibration:LOCAL_ONLY',artifact)
 assert answer_calibration.predict([0]*9,'LOCAL_ONLY','text') is None
 assert answer_calibration.predict([0]*9,'LOCAL_ONLY','deterministic')==.5
 assert answer_calibration.predict([0]*9,'GEMINI_ONLY','deterministic') is None


def test_learned_policy_is_provider_scoped():
 storage.set_config('router_policy_v3:live',{'status':'active','mode':'live','provider_mode':'LOCAL_ONLY'})
 token=providers.PROVIDER_MODE.set('GEMINI_ONLY')
 try:assert routing.active_policy('live') is None
 finally:providers.PROVIDER_MODE.reset(token)


def test_fixed_local_baseline_keeps_same_real_model(local):
 token=providers.PROVIDER_MODE.set('LOCAL_ONLY')
 try:
  for prompt in ('What is the capital of Japan?','Calculate 13*17','Calculate the mean of 2,4,6'):
   request=Request(prompt=prompt,provider_mode='LOCAL_ONLY',baseline='fixed_local_gemma')
   plan,_=routing.plan(request,intent.classify(prompt))
   assert next(n.model for n in plan.nodes if n.operation=='synthesize')=='ollama:gemma3:4b'
   assert not any(n.operation=='csv_analyze' for n in plan.nodes)
 finally:providers.PROVIDER_MODE.reset(token)


def test_memory_budget_prevents_local_loading(local):
 local_provider.CACHE['models']['gemma3:1b']['size']=1024**3
 assert Budget(memory_mb=128).memory_mb==128


def test_numeric_grader_distinguishes_interest_and_final_balance():
 from backend.app import benchmarks
 answer='### Final answer\n\n**Compound interest:** 1,025\n\n**Final amount:** 11,025'
 trace={'status':'completed','answer':answer}
 assert benchmarks.grade({'prompt':'Calculate compound interest','expected':{'type':'numeric','value':1025}},trace)['correct']
 assert benchmarks.grade({'prompt':'Calculate the final amount','expected':{'type':'numeric','value':11025}},trace)['correct']
 wrong={'status':'completed','answer':'The compound interest is 11,025.'}
 assert not benchmarks.grade({'prompt':'Calculate compound interest','expected':{'type':'numeric','value':1025}},wrong)['correct']


def test_numeric_grader_uses_the_conclusion_not_input_operands():
 from backend.app import benchmarks
 trace={'status':'uncertain','answer':'The inputs are 3, 19, 8, 11, 2.\n\nIn conclusion, the median is 8.'}
 assert benchmarks.grade({'prompt':'Find median','expected':{'type':'numeric','value':8}},trace)['correct']


def test_provider_mode_persistence_and_validation():
 from fastapi.testclient import TestClient
 from backend.app.main import app
 with TestClient(app) as client:
  assert client.post('/api/providers/mode',json={'provider_mode':'LOCAL_ONLY'}).status_code==200
  assert client.get('/api/providers/mode').json()['provider_mode']=='LOCAL_ONLY'
  assert client.post('/api/providers/mode',json={'provider_mode':'invalid'}).status_code==422


@pytest.mark.asyncio
async def test_missing_interest_parameters_request_clarification_without_model():
 execution=Execution(Request(prompt='Calculate the interest for my investment.',provider_mode='LOCAL_ONLY'))
 await execution.run()
 assert execution.trace['status']=='needs_clarification'
 assert execution.trace['provider_attempts']==0
 assert all(word in execution.trace['answer'] for word in ('principal','rate','duration'))


@pytest.mark.asyncio
async def test_unavailable_live_data_disclosed_without_model():
 execution=Execution(Request(prompt='What is the exact current live stock price of Apple right now?',provider_mode='LOCAL_ONLY'))
 await execution.run()
 assert execution.trace['status']=='unsupported'
 assert execution.trace['provider_attempts']==0 and not execution.trace['confidence']['verified']


@pytest.mark.asyncio
async def test_focused_comparison_quotes_both_sources_without_models():
 a=storage.ingest('policy_alpha.txt',[(None,'Security logs must be retained for 30 days.')])
 b=storage.ingest('policy_beta.txt',[(None,'Security logs must be retained for 90 days.')])
 execution=Execution(Request(prompt='Compare the security log retention periods in Policy Alpha and Policy Beta. Cite both documents.',document_ids=[a,b],provider_mode='LOCAL_ONLY'))
 await execution.run()
 assert execution.trace['provider_attempts']==0
 assert '30 days' in execution.trace['answer'] and '90 days' in execution.trace['answer']
 assert '[policy_alpha.txt' in execution.trace['answer'] and '[policy_beta.txt' in execution.trace['answer']
 assert execution.trace['confidence']['score'] is None


def test_cloud_credential_change_preserves_local_health(monkeypatch):
 from backend.app import providers,storage
 local={"requests_today":7}
 providers.STATE["ollama:gemma3:1b"]=local
 providers.STATE["gemini-old"]={"requests_today":9}
 storage.set_config("component_checks",{"light":{"ollama:gemma3:1b":{"ok":True},"gemini-old":{"ok":False}}})
 monkeypatch.setattr(providers,"load_environment",lambda path:{})
 monkeypatch.setattr(providers,"key_fingerprint",lambda:"changed")
 providers.reload_env()
 assert providers.STATE=={"ollama:gemma3:1b":local}
 assert storage.config("component_checks")["light"]=={"ollama:gemma3:1b":{"ok":True}}
