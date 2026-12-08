import asyncio
import time
import httpx
import pytest
from backend.app import cloud_providers as c,providers as p,storage

@pytest.fixture
def cloud(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','offline-test')
    monkeypatch.setenv('OPENROUTER_API_KEY','offline-test')
    monkeypatch.setenv('GROQ_FREE_PLAN_CONFIRMED','true')
    monkeypatch.setenv('GROQ_FREE_PLAN_FINGERPRINT',c.fingerprint('groq'))
    monkeypatch.setenv('FREE_TIER_ONLY','true')
    c.CATALOG.clear();c.LOCKS.clear()
    for provider in c.BASES:
        c.CATALOG[provider]={'at':time.time(),'fingerprint':c.fingerprint(provider),'models':{'test':{'id':'test'},'test:free':{'id':'test:free','pricing':{'prompt':'0','completion':'0'}}},'status':'Unknown'}
    yield
    c.CATALOG.clear();c.CLIENT=None

def test_free_policy(cloud):
    assert not c.eligibility('openrouter:test')[0]
    assert c.eligibility('openrouter:test:free')[0]
    assert not c.free_entry({'id':'test:free','pricing':{'prompt':'0','completion':'0','request':'1'}})
    assert not c.free_entry({'id':'test:free','pricing':{'prompt':'NaN','completion':'0'}})

def test_plan_confirmation(cloud,monkeypatch):
    monkeypatch.delenv('GROQ_FREE_PLAN_CONFIRMED')
    assert not c.eligibility('groq:test')[0]

def test_missing_key(cloud,monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY')
    assert not p.availability('groq:test')[0]

def test_auth_scoped_to_provider(cloud):
    p.availability('groq:test')
    p.record_failure('groq:test',p.ProviderError('auth','Invalid account','groq:test'))
    assert not p.availability('groq:test')[0]
    assert p.availability('openrouter:test:free')[0]
    assert not storage.config('credential_block')

def test_recovery(cloud):
    assert p.availability('groq:test')[0]
    p.record_failure('groq:test',p.ProviderError('rate_limit_minute','429','groq:test',retry_after=15))
    assert not p.availability('groq:test')[0]
    p.state('groq:test')['cooldown_until']=time.time()-1
    assert p.availability('groq:test')[0]

def test_key_rotation(cloud,monkeypatch):
    assert p.availability('groq:test')[0]
    p.record_failure('groq:test',p.ProviderError('auth','Invalid account','groq:test'))
    monkeypatch.setenv('GROQ_API_KEY','rotated-test')
    assert not p.availability('groq:test')[0] # requires fresh discovery
    c.CATALOG['groq']['fingerprint']=c.fingerprint('groq')
    assert not p.availability('groq:test')[0] # New credential requires explicit free-plan reconfirmation.
    monkeypatch.setenv('GROQ_FREE_PLAN_FINGERPRINT',c.fingerprint('groq'))
    assert p.availability('groq:test')[0]

def test_no_media_assumption(cloud):
    assert c.capabilities('groq:test')['modalities']==['text']

@pytest.mark.asyncio
async def test_usage_and_free_payload(cloud):
    def respond(request):
        import json
        body=json.loads(request.content)
        assert body['provider']['max_price']=={'prompt':0,'completion':0}
        assert body['provider']['allow_fallbacks'] is False
        return httpx.Response(200,json={'choices':[{'message':{'content':'Tokyo'}}],'usage':{'prompt_tokens':5,'completion_tokens':2,'total_tokens':7}},headers={'x-ratelimit-remaining-requests':'8'})
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    r=await p.generate('openrouter:test:free','Capital?',deadline=time.monotonic()+5)
    assert r['usage']['totalTokenCount']==7 and r['cost']==0
    assert p.model_health('openrouter:test:free')['remaining_provider_quota']=='8'
    assert p.state('openrouter:test:free')['day_count']==1
    await c.CLIENT.aclose()

@pytest.mark.asyncio
async def test_429_no_retry_storm(cloud):
    calls=[]
    def respond(request):
        calls.append(request)
        return httpx.Response(429,json={'error':{'message':'daily quota exhausted'}},headers={'retry-after':'120'})
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with pytest.raises(p.ProviderError) as error:await p.generate('groq:test','Q',deadline=time.monotonic()+5)
    assert error.value.category=='quota_daily' and len(calls)==1
    with pytest.raises(p.ProviderError):await p.generate('groq:test','Q',deadline=time.monotonic()+5)
    assert len(calls)==1
    await c.CLIENT.aclose()

@pytest.mark.asyncio
async def test_deadline(cloud):
    async def respond(request):
        await asyncio.sleep(1)
        return httpx.Response(200,json={})
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with pytest.raises(p.ProviderError) as error:await p.generate('groq:test','Q',deadline=time.monotonic()+.01)
    assert error.value.category=='timeout'
    await c.CLIENT.aclose()

@pytest.mark.asyncio
async def test_native_stream_usage(cloud):
    body='data: {"choices":[{"delta":{"content":"Tokyo"}}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\ndata: [DONE]\n\n'
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(lambda request:httpx.Response(200,text=body)))
    chunks=[]
    async def collect(chunk):chunks.append(chunk)
    result=await c.generate('groq:test','Q',128,None,False,'default',time.monotonic()+5,None,on_chunk=collect)
    assert chunks==['Tokyo'] and result['usage']['totalTokenCount']==3
    await c.CLIENT.aclose()

@pytest.mark.asyncio
async def test_graph_gemini_429_fails_over_to_groq(cloud,live_models,monkeypatch):
    from backend.app.execution import Execution
    from backend.app.schemas import Request
    monkeypatch.setenv('GEMINI_FREE_PLAN_CONFIRMED','true')
    monkeypatch.setenv('GEMINI_FREE_PLAN_FINGERPRINT',p.key_fingerprint())
    monkeypatch.setenv('GEMINI_FREE_MODELS',','.join(p.model_id(t) for t in p.TIERS))
    for tier in p.TIERS:monkeypatch.setenv('GROQ_'+tier.upper()+'_MODEL','test')
    p.client=httpx.AsyncClient(transport=httpx.MockTransport(lambda request:httpx.Response(429,json={'error':{'message':'daily quota exhausted'}})))
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(lambda request:httpx.Response(200,json={'choices':[{'message':{'content':'Tokyo'}}],'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3}})))
    execution=Execution(Request(prompt='What is the capital of Japan?',threshold=.5))
    await execution.run()
    trace=execution.trace
    assert 'Tokyo' in trace['answer']
    assert any(x['provider']=='groq' for x in trace['provider_executions'])
    assert trace['escalation_log'] and trace['provider_attempts']<=6
    assert any(n['provider']=='groq' for plan in trace['plans'] for n in plan['nodes'])
    await c.CLIENT.aclose();await p.client.aclose()

@pytest.mark.asyncio
async def test_request_scoped_concurrent_dedup(cloud,monkeypatch):
    from backend.app.execution import Execution
    from backend.app.schemas import Request,Node
    async def answer(request):
        await asyncio.sleep(.01)
        return httpx.Response(200,json={'choices':[{'message':{'content':'Tokyo'}}],'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3}})
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(answer))
    e=Execution(Request(prompt='What is the capital of Japan?'))
    e.deadline=time.monotonic()+5
    nodes=[Node(id=str(i),component='light',operation='synthesize',kind='model',model='groq:test') for i in range(2)]
    await asyncio.gather(*(e.call_model(n,'groq:test','identical','default') for n in nodes))
    assert e.trace['provider_attempts']==1 and e.trace['tokens']==3 and e.trace['model_calls']==1
    assert sum(bool(x['request_scoped_cache_hit']) for x in e.trace['provider_executions'])==1
    await c.CLIENT.aclose()

@pytest.mark.asyncio
async def test_graph_groq_timeout_switches_provider(cloud,monkeypatch):
    from backend.app.execution import Execution
    from backend.app.schemas import Request
    for tier in p.TIERS:
        monkeypatch.setenv('GROQ_'+tier.upper()+'_MODEL','test')
        monkeypatch.setenv('OPENROUTER_'+tier.upper()+'_MODEL','test:free')
    def respond(request):
        if request.url.host=='api.groq.com':raise httpx.ReadTimeout('injected timeout')
        return httpx.Response(200,json={'choices':[{'message':{'content':'Tokyo'}}],'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3}})
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    e=Execution(Request(prompt='What is the capital of Japan?',threshold=.5))
    await e.run()
    assert 'Tokyo' in e.trace['answer']
    assert any(x['provider']=='openrouter' for x in e.trace['provider_executions'])
    assert e.trace['provider_attempts']<=6
    await c.CLIENT.aclose()

def test_tier_mapping_preserves_advanced_role(cloud,monkeypatch):
    from backend.app import routing
    monkeypatch.setenv('GROQ_ADVANCED_MODEL','test')
    monkeypatch.setenv('GROQ_LIGHT_MODEL','other')
    assert routing.model_for('advanced','live')[0]=='groq:test'
    assert routing.model_for('light','live')[0] is None


def test_reset_header_units():
    assert c.reset_seconds('1m2.5s')==62.5
    assert c.reset_seconds('250ms')==.25
    assert c.reset_seconds('not supplied') is None

@pytest.mark.asyncio
async def test_outage_has_bounded_attempts(cloud):
    calls=[]
    def respond(request):
        calls.append(request)
        return httpx.Response(503,json={'error':{'message':'Service unavailable'}})
    c.CLIENT=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with pytest.raises(p.ProviderError) as e:await p.generate('groq:test','Q',deadline=time.monotonic()+1,max_retries=100)
    assert e.value.category=='server_temporary' and len(calls)==1
    assert not p.state('groq:test').get('active_requests')
    await c.CLIENT.aclose()


def test_exhausted_cloud_uses_local_mapping(cloud,live_models,monkeypatch):
    from backend.app import routing,local_provider
    monkeypatch.setenv('GROQ_LIGHT_MODEL','test')
    monkeypatch.setenv('OPENROUTER_LIGHT_MODEL','test:free')
    monkeypatch.setattr(local_provider,'mappings',lambda tier:['ollama:test'])
    monkeypatch.setattr(local_provider,'availability',lambda model:(True,'installed test fixture'))
    for m in [p.model_id('light'),'groq:test','openrouter:test:free']:
        p.availability(m)
        p.record_failure(m,p.ProviderError('quota_daily','injected quota exhaustion',m,retry_after=60))
    assert routing.model_for('light','live')[0]=='ollama:test'
