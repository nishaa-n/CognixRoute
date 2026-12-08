"""Catalog-validated OpenAI-compatible providers inside the existing graph engine."""
import asyncio
import hashlib
import json
import os
import re
import time
from decimal import Decimal, InvalidOperation
import httpx

BASES={'groq':'https://api.groq.com/openai/v1','openrouter':'https://openrouter.ai/api/v1'}
CATALOG={}
CLIENT=None
LOCKS={}

def name(model):
    return model.split(':',1)[0] if model and model.split(':',1)[0] in BASES else 'ollama' if (model or '').startswith('ollama:') else 'gemini'

def strict():return os.getenv('FREE_TIER_ONLY','true').lower()=='true'
def key(provider):return os.getenv(provider.upper()+'_API_KEY','')
def fingerprint(provider):return hashlib.sha256(key(provider).encode()).hexdigest()[:12]

def free_entry(entry):
    prices=entry.get('pricing',{})
    try:return entry.get('id','').endswith(':free') and 'prompt' in prices and 'completion' in prices and all(Decimal(str(v))==0 for v in prices.values())
    except (InvalidOperation,TypeError):return False

async def discover(force=False):
    global CLIENT
    if CLIENT is None:CLIENT=httpx.AsyncClient(timeout=15)
    for provider,base in BASES.items():
        previous=CATALOG.get(provider,{})
        if not force and previous.get('fingerprint')==fingerprint(provider) and time.time()-previous.get('at',0)<3600:continue
        if not key(provider):
            CATALOG[provider]={'at':time.time(),'models':{},'status':'Not Configured','fingerprint':fingerprint(provider)};continue
        try:
            r=await CLIENT.get(base+'/models',headers={'Authorization':'Bearer '+key(provider)})
            r.raise_for_status()
            CATALOG[provider]={'at':time.time(),'models':{x['id']:x for x in r.json()['data']},'status':'Unknown','fingerprint':fingerprint(provider)}
        except (httpx.HTTPError,ValueError,KeyError):
            CATALOG[provider]={**previous,'at':time.time(),'status':'Offline','models':{},'fingerprint':fingerprint(provider)}
    return summaries()

def entry(model):
    provider=name(model)
    return CATALOG.get(provider,{}).get('models',{}).get(model.split(':',1)[1] if ':' in model else '',{})

def eligibility(model):
    provider=name(model)
    if not key(provider):return False,provider.upper()+'_API_KEY not configured'
    catalog=CATALOG.get(provider,{})
    if catalog.get('fingerprint')!=fingerprint(provider) or time.time()-catalog.get('at',0)>3600:return False,'Model catalog requires refresh'
    e=entry(model)
    if not e:return False,'Model identifier absent from current provider catalog'
    if strict():
        if provider=='openrouter' and not free_entry(e):return False,'Strict free-only policy blocks unverified or paid model'
        if provider=='groq' and (os.getenv('GROQ_FREE_PLAN_CONFIRMED','false').lower()!='true' or os.getenv('GROQ_FREE_PLAN_FINGERPRINT')!=fingerprint(provider)):return False,'Free account plan not confirmed for this credential'
    return True,'Catalog validated; execution health tracked separately'

def candidates(tier):
    out=[]
    for provider in BASES:
        if not key(provider):continue
        for raw in os.getenv(provider.upper()+'_'+tier.upper()+'_MODEL','').split(','):
            if raw.strip():out.append(provider+':'+raw.strip())
    return out

def capabilities(model):
    e=entry(model)
    declared=e.get('input_modalities') or e.get('architecture',{}).get('input_modalities') or ['text']
    # This adapter implements text/image chat. Audio stays on the existing Gemini/local path.
    modalities=[m for m in declared if m in ('text','image')] if e else []
    supported=e.get('supported_parameters',[])+e.get('supported_features',[])
    if any(m in supported for m in ('response_format','json_mode','structured_outputs')):modalities.append('structured_output')
    if 'tools' in supported:modalities.append('tool_calling')
    return {'modalities':modalities,'basis':'provider catalog intersected with implemented adapter capabilities','verified':[]}


def price(model):
    e=entry(model)
    if name(model)=='openrouter' and free_entry(e):return {'input':0,'output':0,'source':BASES['openrouter']+'/models','basis':'verified zero-price catalog entry','currency':'USD'}
    p=e.get('pricing',{})
    try:return {'input':float(Decimal(str(p['prompt']))*1000000),'output':float(Decimal(str(p['completion']))*1000000),'source':BASES[name(model)]+'/models','basis':'provider catalog estimated list price','currency':'USD'}
    except (KeyError,TypeError,ValueError):return None

def summaries():
    from . import providers as p
    rows=[{'provider':p,'configured':bool(key(p)),'status':CATALOG.get(p,{}).get('status','Unknown' if key(p) else 'Not Configured'),'catalog_updated_at':CATALOG.get(p,{}).get('at'),'model_count':len(CATALOG.get(p,{}).get('models',{})),'remaining_quota':None,'quota_basis':'Unknown until response headers report limits','free_plan_basis':'operator confirmed' if os.getenv(p.upper()+'_FREE_PLAN_CONFIRMED')=='true' else 'model pricing validation' if p=='openrouter' else 'unconfirmed'} for p in BASES]
    for row in rows:
        states=[p.model_health(m) for m in p.all_models() if name(m)==row['provider']]
        row['status']='Not Configured' if not row['configured'] else 'Available' if any(x['provider_status']=='Available' for x in states) else 'Rate Limited' if any(x['provider_status']=='Rate Limited' for x in states) else row['status']
        row['models']=states
    return rows

def reset_seconds(raw):
    if not raw:return None
    try:return max(0,float(raw))
    except (TypeError,ValueError):pass
    parts=re.findall(r"([\d.]+)(ms|h|m|s)",str(raw))
    if parts:return sum(float(n)*{'ms':.001,'s':1,'m':60,'h':3600}[unit] for n,unit in parts)
    try:
        from email.utils import parsedate_to_datetime
        return max(0,parsedate_to_datetime(raw).timestamp()-time.time())
    except (ValueError,TypeError,OverflowError):return None


async def generate(model,prompt,max_tokens,attachments,json_mode,purpose,deadline,on_attempt,on_chunk=None):
    from . import providers as p, storage
    global CLIENT
    provider=name(model)
    if p.PROVIDER_MODE.get()!='HYBRID_FREE':raise p.ProviderError('unavailable','Provider excluded by selected mode',model)
    if any(not a['mime'].startswith('image/') for a in attachments or []):raise p.ProviderError('invalid_request','Audio requires the existing Gemini or local transcription path',model)
    if attachments and 'image' not in capabilities(model)['modalities']:raise p.ProviderError('invalid_request','Model does not declare image input support',model)
    await discover()
    ok,reason=eligibility(model)
    if not ok:raise p.ProviderError('unavailable',reason,model)
    account=fingerprint(provider)
    active=False
    lock=LOCKS.setdefault((id(asyncio.get_running_loop()),provider,account,model),asyncio.Lock())
    try:
        async with asyncio.timeout(max(0,deadline-time.monotonic()) if deadline else 45):
            async with lock:
                ok,reason=p.availability(model)
                if not ok:raise p.ProviderError('cooldown',reason,model)
                quota=p.state(model)
                headers=quota.get('quota_headers',{})
                remaining=headers.get('x-ratelimit-remaining-tokens')
                reset=reset_seconds(headers.get('x-ratelimit-reset-tokens'))
                try:
                    if remaining is not None and reset and time.time()<quota.get('quota_updated_at',0)+reset and int(remaining)<len(prompt)//4+max_tokens:
                        raise p.ProviderError('rate_limit_tokens','Observed token allowance insufficient for next request',model,quota['quota_updated_at']+reset-time.time(),attempts=0)
                except ValueError:pass
                await p._respect_rpm(model,deadline)
                if on_attempt:await on_attempt()
                p._count_request(model)
                p.state(model)["active_requests"]=p.state(model).get("active_requests",0)+1
                active=True
                payload={'model':model.split(':',1)[1],'messages':[{'role':'system','content':p.system_prompt(purpose,json_mode=json_mode)},{'role':'user','content':prompt}],'max_tokens':max_tokens}
                effective_max_tokens=max_tokens
                supported_params=(entry(model).get('supported_parameters') or [])
                if provider=='groq' and 'gpt-oss' in model:
                    payload['reasoning_effort']='low'
                    effective_max_tokens=max(max_tokens,128)
                if provider=='openrouter' and ('reasoning' in supported_params or any(k in model.lower() for k in ('nemotron','lfm','gpt-oss','deepseek-r1'))):
                    payload['reasoning']={'effort':'low'}
                    effective_max_tokens=max(max_tokens,512)
                payload['max_tokens']=effective_max_tokens
                if attachments:
                    import base64
                    payload['messages'][1]['content']=[{'type':'text','text':prompt}]+[{'type':'image_url','image_url':{'url':'data:'+a['mime']+';base64,'+base64.b64encode(a['payload']).decode()}} for a in attachments]
                if json_mode:payload['response_format']={'type':'json_object'}
                if provider=='openrouter':payload['provider']={'allow_fallbacks':False,'max_price':{'prompt':0,'completion':0}} if strict() else {'allow_fallbacks':False}
                if on_chunk:
                    payload['stream']=True
                    payload['stream_options']={'include_usage':True}
                t=time.perf_counter()
                if on_chunk:
                    async with CLIENT.stream('POST',BASES[provider]+'/chat/completions',headers={'Authorization':'Bearer '+key(provider)},json=payload) as response:
                        if response.status_code>=400:
                            raw=await response.aread()
                            r=httpx.Response(response.status_code,headers=response.headers,content=raw)
                        else:
                            chunks=[];stream_usage={}
                            async for line in response.aiter_lines():
                                if not line.startswith('data:'):continue
                                raw=line[5:].strip()
                                if raw=='[DONE]':break
                                event=json.loads(raw)
                                if event.get('error'):raise p.ProviderError('empty_response','Provider stream failed',model,attempts=1)
                                if event.get('usage'):stream_usage=event['usage']
                                for choice in event.get('choices',[]):
                                    chunk=choice.get('delta',{}).get('content')
                                    if chunk:
                                        chunks.append(chunk)
                                        await on_chunk(chunk)
                            r=httpx.Response(200,headers=response.headers,json={'choices':[{'message':{'content':''.join(chunks)}}],'usage':stream_usage})
                else:
                    r=await CLIENT.post(BASES[provider]+'/chat/completions',headers={'Authorization':'Bearer '+key(provider)},json=payload)
                st=p.state(model)
                st['quota_headers']={k:v for k,v in r.headers.items() if k.lower().startswith('x-ratelimit-') or k.lower()=='retry-after'}
                st['quota_updated_at']=time.time()
                if r.status_code>=400:
                    try:body=r.json()
                    except ValueError:body={}
                    category,message,retry=p.classify_http(r.status_code,body,r.headers)
                    if provider=='openrouter' and r.status_code==429:
                        account_wide=category in ('quota_daily','quota_project') or r.headers.get('x-ratelimit-remaining-requests')=='0' or 'free-models-per-day' in json.dumps(body).lower() or 'daily' in message.lower()
                        if account_wide:
                            blocks=storage.config('cloud_account_blocks',{}) or {}
                            blocks[provider]={'fingerprint':account,'until':time.time()+(retry or 60),'reason':message}
                            storage.set_config('cloud_account_blocks',blocks)
                    raise p.ProviderError(category,message,model,retry,attempts=1)
                try:
                    data=r.json();answer=data['choices'][0]['message']['content']
                    if not isinstance(answer,str) or not answer.strip():raise ValueError()
                except (ValueError,KeyError,IndexError,TypeError):raise p.ProviderError('empty_response','Invalid or empty provider response',model,attempts=1)
                u=data.get('usage',{})
                r_toks=(u.get('completion_tokens_details') or {}).get('reasoning_tokens',0)
                usage={'promptTokenCount':u['prompt_tokens'],'candidatesTokenCount':u.get('completion_tokens',0),'thoughtsTokenCount':r_toks,'totalTokenCount':u.get('total_tokens',u['prompt_tokens']+u.get('completion_tokens',0))} if isinstance(u.get('prompt_tokens'),int) and isinstance(u.get('completion_tokens'),int) else {}
                elapsed=round((time.perf_counter()-t)*1000,2)
                p.record_success(model,elapsed)
                for scope in ('requests','tokens'):
                    if st['quota_headers'].get('x-ratelimit-remaining-'+scope)=='0':
                        reset=reset_seconds(st['quota_headers'].get('x-ratelimit-reset-'+scope))
                        st['cooldown_until']=max(st['cooldown_until'],time.time()+(reset or 60))
                        st['last_error_category']='rate_limit_tokens' if scope=='tokens' else 'rate_limit_minute'
                p._persist()
                return {'text':answer,'model':model,'provider':provider,'usage':usage,'cost':p.cost_from_usage(model,usage),'latency_ms':elapsed,'attempts':1,'finish_reason':data.get('choices',[{}])[0].get('finish_reason')}
    except (httpx.TimeoutException,TimeoutError):
        error=p.ProviderError('timeout','Provider request deadline exceeded',model,attempts=1)
    except (ValueError,KeyError,TypeError):
        error=p.ProviderError('empty_response','Invalid provider stream',model,attempts=1)
    except httpx.HTTPError:
        error=p.ProviderError('network','Provider network failure',model,attempts=1)
    except p.ProviderError as error_value:error=error_value
    finally:
        if active:p.state(model)["active_requests"]=max(0,p.state(model).get("active_requests",0)-1)
    p.record_failure(model,error)
    raise error
