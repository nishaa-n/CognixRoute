"""Bounded functional role checks. Health probes never bypass provider cooldowns.
Successful checks expire after six hours; UI polling itself makes no provider calls.
"""
import asyncio
import json
import time
from . import providers, routing, storage

TTL = providers.ROLE_CHECK_TTL
_LOCK = asyncio.Lock()
CHECKS = {
    'light': ('What is the capital of Japan? Return JSON {"capital":"..."}.', {'capital': 'Tokyo'}),
    'medium': ('Explain the distinction by returning JSON with boolean fields: evaporation_is_liquid_to_gas, condensation_is_gas_to_liquid.', {'evaporation_is_liquid_to_gas': True, 'condensation_is_gas_to_liquid': True}),
    'advanced': ('A shop has 17 boxes of 24 pens, sells 135 pens, then packs the rest into packets of 7. Return JSON with integer fields full_packets and leftover_pens. Work out the multi-step calculation.', {'full_packets': 39, 'leftover_pens': 0}),
    'verifier': ('Independently verify both claims. A: 17*24-135=273. B: 17*24-135=280. Return JSON with booleans claim_a_correct and claim_b_correct.', {'claim_a_correct': True, 'claim_b_correct': False}),
}


def saved(tier, model):
    return (storage.config('component_checks', {}) or {}).get(tier, {}).get(model, {})


def resolve(tier, mode='live'):
    primary = providers.model_id(tier)
    ph = providers.model_health(primary) if primary else {}
    candidates = list(dict.fromkeys(filter(None, [primary] + providers.fallback_models(tier))))
    selected, _ = routing.model_for(tier, mode)
    check = saved(tier, selected or primary)
    healthy = bool(selected and providers.availability(selected)[0] and providers.model_health(selected)['status'] == 'available' and check.get('ok') and time.time()-check['at'] < TTL)
    if tier in routing.disabled():
        healthy = False
    sandbox = mode == 'sandbox' and tier not in routing.disabled()
    return {'model': 'sandbox-fixture' if sandbox else selected or primary,
            'available': sandbox or healthy, 'fallback_active': bool(selected and selected != primary and not sandbox),
            'primary_health': ph, 'functional_test': check, 'reason': failure_reason(tier, selected), 'recovery_at': recovery_at(tier),
            'status': 'sandbox' if sandbox else ('fallback available' if healthy and selected != primary else 'available' if healthy else 'disabled' if tier in routing.disabled() else ph.get('status', 'not configured') if ph.get('status') != 'available' else 'functional check required')}


async def test_component(tier, force=False, models=None):
    async with _LOCK:
        failures = []
        for model in dict.fromkeys(filter(None, models if models is not None else [providers.model_id(tier)] + providers.fallback_models(tier))):
            previous = saved(tier, model)
            attemptable, reason = providers.availability(model)
            if not attemptable:
                failures.append({'model': model, 'error': reason})
                continue
            if not force and previous and time.time()-previous['at'] < (TTL if previous.get('ok') else 3600 if previous.get('category') == 'functional_failure' else 300):
                if previous.get('ok') and providers.model_health(model)['status'] == 'available':
                    return {**previous, 'cached': True, 'primary_failures': failures}
                if not previous.get('ok'):
                    failures.append(previous)
                    continue
            if not model.startswith("ollama:") and not reserve_probe():
                failures.append({'model':model, 'category':'probe_budget', 'error':'Health probe budget exhausted; inference quota is prioritized', 'recovery_at':probe_recovery()})
                break
            prompt, expected = CHECKS[tier]
            started = time.perf_counter()
            result = {'model': model, 'component': tier, 'at': time.time(), 'test': 'role-specific functional input/output check'}
            try:
                response = await providers.generate(model, prompt, purpose="reasoning" if tier=="advanced" else "default", json_mode=True, max_tokens=1536 if tier == "advanced" else 768,
                    max_retries=0, deadline=time.monotonic()+45,
                    thinking_level='LOW' if model.startswith('gemini-3') and tier != 'advanced' else None)
                text = response['text'].strip()
                if text.startswith('```'):
                    text = text.split('\n', 1)[-1].rsplit('```', 1)[0]
                answer = json.loads(text)
                if not isinstance(answer,dict):raise ValueError("Expected JSON object")
                ok = all(type(answer.get(k)) is type(v) and answer.get(k) == v for k,v in expected.items())
                result.update(ok=ok, output=answer, expected=expected, usage=response['usage'], estimated_api_cost_usd=response['cost'], attempts=response['attempts'])
                if not ok:
                    result.update(category='functional_failure', error='Output did not pass independent reference checks')
            except providers.ProviderError as error:
                result.update(ok=False, category=error.category, error=str(error))
            except (ValueError, TypeError, KeyError):
                result.update(ok=False, category='functional_failure', error='Expected structured functional output was not returned')
            result['latency_ms'] = round((time.perf_counter()-started)*1000, 2)
            all_checks = storage.config('component_checks', {}) or {}
            all_checks.setdefault(tier, {})[model] = result
            storage.set_config('component_checks', all_checks)
            if result['ok']:
                return {**result, 'fallback_active': model != providers.model_id(tier), 'primary_failures': failures}
            failures.append(result)
        return {'ok': False, 'component': tier, 'failures': failures, 'error': 'No configured model passed the role check'}


async def monitor():
    while True:
        token=providers.PROVIDER_MODE.set(storage.config("provider_mode","HYBRID_FREE"))
        try:
            from . import local_provider
            await providers.cloud_providers.discover()
            if time.time()-local_provider.CACHE["at"]>60:await local_provider.refresh()
            for tier in providers.TIERS:
                if tier not in routing.disabled() and providers.model_id(tier):
                    # Check primaries again after cooldown, even while a fallback works.
                    if not resolve(tier)["available"] or not saved(tier, providers.model_id(tier)).get("ok"):
                        await test_component(tier)
            for tier in providers.TIERS:
                if providers.PROVIDER_MODE.get()=="GEMINI_ONLY":break
                if tier in routing.disabled():continue
                for model in local_provider.mappings(tier):
                    # Local role checks do not consume cloud quota. Failed checks remain quarantined.
                    await test_component(tier,models=[model])
            if providers.PROVIDER_MODE.get()!="LOCAL_ONLY":await discover_operational()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            storage.set_config("health_monitor_error", {"at":time.time(), "category":type(error).__name__})
        finally:providers.PROVIDER_MODE.reset(token)
        await asyncio.sleep(60)



def probe_recovery():
    probes = storage.config('health_probe_log', []) or []
    now = time.time()
    hourly = [t for t in probes if now-t < 3600]
    daily = [t for t in probes if now-t < 86400]
    times = ([min(hourly)+3600] if len(hourly)>=8 else []) + ([min(daily)+86400] if len(daily)>=32 else [])
    return max(times) if times else now


def reserve_probe():
    now = time.time()
    probes = [t for t in (storage.config('health_probe_log', []) or []) if now-t < 86400]
    if sum(now-t<3600 for t in probes)>=8 or len(probes)>=32:
        return False
    storage.set_config('health_probe_log',probes+[now])
    return True


def failure_reason(tier, selected=None):
    models = list(dict.fromkeys(filter(None,[providers.model_id(tier)]+providers.fallback_models(tier))))
    reasons = []
    if providers.PROVIDER_MODE.get()=="LOCAL_ONLY" and not any(model.startswith('ollama:') for model in models):
        failures=[check for model,check in (storage.config('component_checks',{}) or {}).get(tier,{}).items() if model.startswith('ollama:') and not check.get('ok')]
        return 'No validated local model configured for this role. '+('; '.join(check.get('model','')+': '+check.get('error','functional check failed') for check in failures[-3:]) if failures else 'Local installation and functional validation are required.')+' Gemini is excluded by LOCAL_ONLY.'
    for model in models:
        health = providers.model_health(model)
        check = saved(tier,model)
        if not providers.availability(model)[0]:
            reasons.append(f"{model}: {health.get('last_error_category') or health['status']} — {health.get('last_error') or health['reason']}")
        elif check and not check.get('ok'):
            reasons.append(f"{model}: {check.get('category')} — {check.get('error')}")
    if selected and resolve_available(tier,selected):
        return ('Operational fallback: '+selected+'. ' if selected!=providers.model_id(tier) else 'Operational primary. ') + '; '.join(reasons)
    return '; '.join(reasons) or 'Functional validation pending; provider quota balance is unknown'


def resolve_available(tier,model):
    check=saved(tier,model)
    return bool(providers.availability(model)[0] and providers.model_health(model)['status']=='available' and check.get('ok') and time.time()-check['at']<TTL)


def recovery_at(tier):
    times=[]
    for model in filter(None,[providers.model_id(tier)]+providers.fallback_models(tier)):
        health=providers.model_health(model);check=saved(tier,model)
        at=health.get('recovery_at')
        if check.get('category')=='functional_failure':at=max(at or 0,check['at']+3600)
        if at and at>time.time():times.append(at)
    return min(times) if times else None


def compatible(model,tier):
    # General-purpose text generation only. Specialized image, speech, agent and embedding APIs do not replace reasoning roles.
    import re
    return bool('generateContent' in model.get('methods',[]) and model.get('input_token_limit',0)>=32768 and re.fullmatch(r'gemini-\d+(?:\.\d+)?-(?:flash|pro)(?:-preview)?', model['id']) and (tier!='advanced' or 'lite' not in model['id']))


async def discover_operational():
    missing=[t for t in providers.TIERS if t not in routing.disabled() and not resolve(t)['available']]
    if not missing:return {'ok':True,'reason':'All enabled roles operational; no probes needed'}
    previous=storage.config('automatic_discovery',{}) or {}
    if time.time()-previous.get('at',0)<3600:return {**previous,'cached':True}
    if probe_recovery()>time.time():return {'ok':False,'reason':'Probe budget reserved for inference','recovery_at':probe_recovery()}
    checked=[]
    # Recover configured free cloud fallbacks before attempting new Gemini IDs.
    # Gemini credentials/catalog health must not gate other providers' recovery.
    await providers.cloud_providers.discover()
    for tier in missing:
        candidates=[m for m in providers.fallback_models(tier) if providers.provider_name(m) in providers.cloud_providers.BASES]
        if tier=='verifier':
            synth,_=routing.model_for('advanced','live')
            candidates.sort(key=lambda m:m==synth)
        for model in dict.fromkeys(candidates):
            if len(checked)>=4 or probe_recovery()>time.time():break
            if not providers.availability(model)[0]:continue
            check=saved(tier,model)
            if check and not check.get('ok') and time.time()-check['at']<3600:continue
            result=await test_component(tier,models=[model])
            checked.append({'tier':tier,'model':model,'ok':result.get('ok'),'result':result})
            if result.get('ok'):
                assignments=storage.config('operational_models',{}) or {}
                assignments[tier]=list(dict.fromkeys([model]+assignments.get(tier,[])))[:3]
                storage.set_config('operational_models',assignments)
                break
    missing=[tier for tier in missing if not resolve(tier)['available']]
    result={'ok':not missing,'at':time.time(),'checked':checked,'note':'Current functional checks only; remaining quota is not inferred'}
    if not missing or not providers.key_fingerprint() or len(checked)>=4 or probe_recovery()>time.time():
        if missing:result['reason']='Unresolved roles; no eligible discovery path or probe budget available'
        storage.set_config('automatic_discovery',result)
        return result
    discovery=await providers.discover_models()
    if not discovery.get('ok'):return {**result,'ok':False,'gemini_discovery':discovery}

    # Newest version first; stable general-purpose Flash/Pro, no aliases that can share an unknown quota.
    import re
    candidates=sorted(discovery['models'],key=lambda m:tuple(int(n) for n in re.findall(r'\d+',m['id'])[:2]),reverse=True)
    for tier in missing:
        for entry in candidates:
            model=entry['id']
            if len(checked)>=4 or probe_recovery()>time.time():break
            if not compatible(entry,tier) or model in [providers.model_id(tier)]+providers.fallback_models(tier):continue
            check=saved(tier,model)
            if not providers.availability(model)[0] or check and time.time()-check['at']<3600:continue
            result=await test_component(tier,models=[model])
            checked.append({'tier':tier,'model':model,'ok':result.get('ok'),'result':result})
            if result.get('ok'):
                assignments=storage.config('operational_models',{}) or {}
                assignments[tier]=list(dict.fromkeys(assignments.get(tier,[])+[model]))[-3:]
                storage.set_config('operational_models',assignments)
                break
    result={'ok':all(resolve(tier)['available'] for tier in missing),'at':time.time(),'checked':checked,'note':'Successful execution establishes availability now, not a remaining provider quota balance'}
    storage.set_config('automatic_discovery',result)
    return result
