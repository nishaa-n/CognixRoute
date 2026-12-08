import time
import pytest
from backend.app import providers, routing, storage, component_health


def test_component_uses_operational_fallback(live_models, monkeypatch):
    primary=providers.model_id('advanced');fallback=providers.model_id('medium')
    monkeypatch.setenv('GEMINI_ADVANCED_FALLBACK_MODEL',fallback)
    providers.record_failure(primary,providers.ProviderError('quota_daily','Daily quota exhausted',primary))
    providers.record_success(fallback,12)
    storage.set_config('component_checks',{'advanced':{fallback:{'ok':True,'at':time.time()}}})
    assert routing.component_available('advanced','live')[0]
    row=component_health.resolve('advanced')
    assert row['available'] and row['fallback_active'] and row['model']==fallback
    assert row['primary_health']['status']=='exhausted'
    storage.set_config('disabled',['advanced'])
    assert not component_health.resolve('advanced')['available']


@pytest.mark.asyncio
async def test_verifier_rejects_wrong_functional_answer(live_models,monkeypatch):
    async def generate(*args,**kwargs):
        return {'text':'{"claim_a_correct":true,"claim_b_correct":true}', 'usage':{'totalTokenCount':25},'cost':.00001,'attempts':1}
    monkeypatch.setattr(providers,'generate',generate)
    result=await component_health.test_component('verifier',True)
    assert not result['ok']
    assert result['failures'][0]['category']=='functional_failure'
    assert not component_health.resolve('verifier')['available']


@pytest.mark.asyncio
async def test_role_checks_and_cached_metrics(live_models,monkeypatch):
    calls=[]
    async def generate(*args,**kwargs):
        calls.append(args)
        providers.record_success(args[0],10)
        return {'text':'{"full_packets":39,"leftover_pens":0}', 'usage':{'totalTokenCount':42},'cost':.00001,'attempts':1}
    monkeypatch.setattr(providers,'generate',generate)
    result=await component_health.test_component('advanced')
    assert result['ok'] and result['usage']['totalTokenCount']==42
    assert (await component_health.test_component('advanced'))['cached']
    assert len(calls)==1
    assert component_health.resolve('advanced')['available']
    checks=storage.config('component_checks');checks['advanced'][providers.model_id('advanced')]['at']=time.time()-component_health.TTL-1
    storage.set_config('component_checks',checks)
    assert not component_health.resolve('advanced')['available']


def test_configuration_failure_recovery_is_bounded(live_models):
    model=providers.model_id('light')
    providers.record_failure(model,providers.ProviderError('auth','Credential rejected',model))
    assert not providers.availability(model)[0]
    providers.state(model)['last_failure']=time.time()-3601
    storage.set_config('credential_block',{})
    assert providers.availability(model)[0]


def test_probe_budget_and_functional_quarantine(live_models):
    for _ in range(8):assert component_health.reserve_probe()
    assert not component_health.reserve_probe()
    assert component_health.probe_recovery()>time.time()


@pytest.mark.asyncio
async def test_discovery_only_promotes_passing_full_model(live_models,monkeypatch):
    for t in providers.TIERS:
        providers.record_success(providers.model_id(t),1)
    checks={t:{providers.model_id(t):{'ok':True,'at':time.time()}} for t in providers.TIERS}
    checks['advanced'][providers.model_id('advanced')]={'ok':False,'at':time.time(),'category':'quota_daily'}
    storage.set_config('component_checks',checks)
    providers.record_failure(providers.model_id('advanced'),providers.ProviderError('quota_daily','daily quota',providers.model_id('advanced')))
    async def discover():
        return {'ok':True,'models':[
            {'id':'gemini-3.8-flash','methods':['generateContent'],'input_token_limit':1048576},
            {'id':'gemini-3.8-flash-image','methods':['generateContent'],'input_token_limit':1048576}]}
    async def generate(model,*args,**kwargs):
        providers.record_success(model,10)
        return {'text':'{"full_packets":39,"leftover_pens":0}','usage':{'totalTokenCount':42},'cost':None,'attempts':1}
    monkeypatch.setattr(providers,'discover_models',discover)
    monkeypatch.setattr(providers,'generate',generate)
    # Keep the verifier healthy on a separate existing model in this fixture.
    monkeypatch.setenv('GEMINI_VERIFIER_MODEL',providers.model_id('light'))
    storage.set_config('component_checks',{**checks,'verifier':{providers.model_id('light'):{'ok':True,'at':time.time()}}})
    result=await component_health.discover_operational()
    assert result['checked'][0]['model']=='gemini-3.8-flash'
    assert component_health.resolve('advanced')['available']
    assert routing.model_for('advanced','live')[0]=='gemini-3.8-flash'
    assert providers.fallback_models('advanced')==['gemini-3.8-flash']
    assert (await component_health.discover_operational())['reason'].startswith('All enabled')


@pytest.mark.asyncio
async def test_wrong_role_output_is_not_reprobed_every_minute(live_models,monkeypatch):
    calls=[]
    async def generate(*args,**kwargs):
        calls.append(args)
        return {'text':'{"capital":"wrong"}','usage':{},'cost':None,'attempts':1}
    monkeypatch.setattr(providers,'generate',generate)
    assert not (await component_health.test_component('light'))['ok']
    assert not (await component_health.test_component('light'))['ok']
    assert len(calls)==1
    assert component_health.recovery_at('light')>time.time()


def test_shared_model_counter_is_persisted_per_attempt(live_models):
    model=providers.model_id('advanced')
    assert model==providers.model_id('verifier')
    providers._count_request(model);providers._count_request(model)
    providers.STATE.clear()
    assert providers.model_health(model)['requests_today']==2


def test_retry_after_and_error_categories(live_models):
    assert providers.classify_http(429,{}, {'retry-after':'600'})[2]==600
    model=providers.model_id('light')
    providers.record_failure(model,providers.ProviderError('rate_limit_minute','minute limit',model,600))
    assert providers.model_health(model)['recovery_at']>=time.time()+599
    assert providers.classify_http(401,{})[0]=='auth'
    assert providers.classify_http(404,{})[0]=='model_not_found'


def test_auth_failure_blocks_other_models_without_probing(live_models):
    model=providers.model_id('light')
    providers.record_failure(model,providers.ProviderError('auth','Invalid existing credential',model))
    assert not providers.availability(providers.model_id('medium'))[0]
    assert providers.model_health(providers.model_id('medium'))['status']=='auth_error'
    assert providers.model_health(providers.model_id('medium'))['recovery_at']>time.time()
