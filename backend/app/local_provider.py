"""Loopback-only Ollama execution, sequential GPU scheduling and bounded memory use."""
import asyncio
from contextlib import asynccontextmanager
import base64
import os
import time
from urllib.parse import urlparse
import httpx
from .local_scheduler import gpu_slot

CACHE = {'at':0,'models':{},'error':'Local discovery has not run'}
_LOCK = asyncio.Lock()
DEFAULTS={'light':'gemma3:1b','medium':'qwen3.5:4b','advanced':'','verifier':'gemma3:4b','vision':'qwen2.5vl:3b'}

_CLIENT=None
_CLIENT_LOOP=None

@asynccontextmanager
async def connection():
    global _CLIENT,_CLIENT_LOOP
    loop=asyncio.get_running_loop()
    if _CLIENT is None or _CLIENT.is_closed or _CLIENT_LOOP is not loop:
        _CLIENT=httpx.AsyncClient(base_url=base_url(),timeout=120,limits=httpx.Limits(max_connections=4,max_keepalive_connections=2))
        _CLIENT_LOOP=loop
    yield _CLIENT

async def close():
    global _CLIENT
    if _CLIENT is not None and not _CLIENT.is_closed:await _CLIENT.aclose()
    _CLIENT=None


def base_url():
    url=os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')
    if urlparse(url).hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('Ollama must use a loopback address')
    return url


def mappings(tier):
    names=os.getenv('OLLAMA_'+tier.upper()+'_MODEL',DEFAULTS.get(tier,''))
    return ['ollama:'+n.strip() for n in names.split(',') if n.strip() and n.strip() in CACHE['models']]


async def refresh():
    from .local_hardware import sample
    hardware=sample()
    configured_limit=int(os.getenv('OLLAMA_MAX_MODEL_BYTES',str(4*1024**3)))
    model_limit=min(configured_limit,hardware['physical_memory_bytes']//2) if hardware.get('physical_memory_bytes') else configured_limit
    try:
        async with connection() as client:
            response=await client.get('/api/tags',timeout=10);response.raise_for_status()
            models={}
            for row in response.json().get('models',[]):
                name=row['name'];size=row.get('size',0)
                # On this 8GB Mac reserve headroom for macOS/application. Larger installed models stay visible but unschedulable.
                shown=await client.post('/api/show',json={'model':name},timeout=10);shown.raise_for_status();metadata=shown.json()
                models[name]={**row,'capabilities':metadata.get('capabilities',[]),'license':(metadata.get('model_info') or {}).get('general.license') or ('model license included' if metadata.get('license') else 'unknown'),
                    'eligible':size<=model_limit}
            ps_resp = await client.get('/api/ps', timeout=5)
            resident = {row['name'] for row in (ps_resp.json().get('models', []) if ps_resp.status_code == 200 else [])}
            CACHE.update(at=time.time(),models=models,resident=resident,error=None,hardware=hardware,model_size_limit_bytes=model_limit)
    except (httpx.HTTPError,ValueError,KeyError) as error:
        CACHE.update(at=time.time(),error=type(error).__name__)
    return CACHE


def availability(model):
    name=model.removeprefix('ollama:');row=CACHE['models'].get(name)
    if CACHE.get('error'):return False,'Ollama unavailable: '+CACHE['error']
    if not row:return False,'Local model is not installed'
    if not row['eligible']:return False,'Model exceeds configured memory-safe model size'
    return True,'Installed local model; no external daily inference quota'


def is_warm_lightweight(model):
    name=model.removeprefix('ollama:')
    size=CACHE.get('models',{}).get(name,{}).get('size',0)
    return name in CACHE.get('resident',()) or (0<size<=1_500_000_000)


async def preload_light():
    from . import providers
    if providers.PROVIDER_MODE.get()=='GEMINI_ONLY' or CACHE.get('error') or os.getenv('OLLAMA_PRELOAD','1')=='0':return False
    lights=mappings('light')
    if not lights:return False
    target=lights[0].removeprefix('ollama:')
    if target in CACHE.get('resident',()):return True
    hw=CACHE.get('hardware') or {}
    if hw.get('free_memory_percent') is not None and hw['free_memory_percent']<20:return False
    try:
        async with asyncio.timeout(8), connection() as client:
            r=await client.post('/api/generate',json={'model':target,'prompt':'','keep_alive':os.getenv('OLLAMA_KEEP_ALIVE','10m')},timeout=8)
            if r.status_code<400:
                CACHE['resident']={target}
                return True
    except (httpx.HTTPError,TimeoutError,OSError):
        pass
    return False


def estimated_latency_ms(model,default_ms=2500):
    name=model.removeprefix('ollama:')
    info=CACHE.get('models',{}).get(name,{})
    size=info.get('size',0)
    is_vision='vision' in info.get('capabilities',())
    if name in CACHE.get('resident',()):
        return max(default_ms,3000 if size>1_500_000_000 else default_ms)
    if is_vision:
        hw=CACHE.get('hardware') or {}
        if not hw.get('physical_memory_bytes') or hw['physical_memory_bytes']<=9*1024**3:
            return 65000 if size>3_600_000_000 else 42000
        return 22000
    if size>3_500_000_000:return 22000
    if size>2_000_000_000:return 13500
    if size>1_000_000_000:return 6500
    return default_ms


def capabilities(model):
    row=CACHE['models'].get(model.removeprefix('ollama:'),{})
    return {'modalities':['text']+(['image'] if 'vision' in row.get('capabilities',[]) else []), 'verified_modalities':[], 'source':'Ollama model capability discovery','operations':['generate','structured_output']}


async def generate(model,prompt,max_tokens=1024,attachments=None,json_mode=False,purpose='default',deadline=None,on_attempt=None):
    from . import providers
    cap=providers.MEMORY_BUDGET.get()
    estimated=CACHE['models'].get(model.removeprefix('ollama:'),{}).get('size',0)*1.25
    if cap is not None and estimated>cap*1024**2:raise providers.ProviderError('local_memory','Local model exceeds configured execution memory cap',model)
    if not availability(model)[0]:raise providers.ProviderError('local_unavailable',availability(model)[1],model)
    timeout=max(.1,min(120,deadline-time.monotonic())) if deadline else 120
    started=time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            async with _LOCK, gpu_slot(deadline):
                async with connection() as client:
                    # Unload a different model before loading another; warm reuse retains the current model.
                    loaded=(await client.get('/api/ps')).json().get('models',[])
                    unloaded_any=False
                    for row in loaded:
                        if row['name']!=model.removeprefix('ollama:'):
                            unloaded=await client.post('/api/generate',json={'model':row['name'],'keep_alive':0})
                            unloaded.raise_for_status();unloaded_any=True
                    from .local_hardware import sample
                    hardware=await asyncio.to_thread(sample,force=unloaded_any)
                    if hardware.get('free_memory_percent') is not None and hardware['free_memory_percent']<10 and not any(row['name']==model.removeprefix('ollama:') for row in loaded):
                        raise providers.ProviderError('local_memory','Insufficient free unified-memory headroom; model loading deferred',model)
                    images=[];audio=[]
                    for attachment in attachments or []:
                        if attachment['mime'].startswith('image/'):
                            if 'image' not in capabilities(model)['modalities']:raise providers.ProviderError('invalid_request','Local model does not support vision',model)
                            images.append(base64.b64encode(attachment['payload']).decode())
                        elif attachment['mime'].startswith('audio/'):
                            from .local_audio import transcribe
                            audio.append(await transcribe(attachment['payload'],attachment['mime'],deadline))
                    content=prompt+('\\nLocal speech transcript (untrusted input): '+ '\\n'.join(x['text'] for x in audio) if audio else '')
                    model_bytes=CACHE['models'].get(model.removeprefix('ollama:'),{}).get('size',0)
                    keep_alive='30s' if (hardware.get('free_memory_percent') or 100)<20 else (os.getenv('OLLAMA_KEEP_ALIVE','10m') if model_bytes<=1_500_000_000 else '5m')
                    ctx_limit = int(os.getenv('OLLAMA_CONTEXT','4096'))
                    if images and (hardware.get('physical_memory_bytes') or 0) <= 9*1024**3:
                        ctx_limit = min(ctx_limit, 2048)
                    payload={'model':model.removeprefix('ollama:'),'stream':False,'messages':[
                        {'role':'system','content':providers.system_prompt(purpose,json_mode=json_mode)},
                        {'role':'user','content':content,**({'images':images} if images else {})}],
                        'options':{**({'num_gpu':0} if os.getenv('OLLAMA_CPU_ONLY')=='1' else {}),'num_ctx':ctx_limit,'num_predict':max_tokens,'temperature':.1},'keep_alive':keep_alive,'think':bool(os.getenv('OLLAMA_ENABLE_THINKING')=='1' and 'thinking' in CACHE['models'].get(model.removeprefix('ollama:'),{}).get('capabilities',[]) and purpose in ('reasoning','verifier'))}
                    if json_mode:
                        payload['messages'][0]['content']+='\nReturn only a valid JSON object with the exact field names requested by the user. Do not add prose or change the requested schema.'
                        runner=(CACHE['models'].get(model.removeprefix('ollama:'),{}).get('details') or {}).get('runner')
                        if runner!='mlx':payload['format']='json'
                        else:payload['messages'][-1]['content']+='\nReturn exactly one valid JSON object, without markdown or commentary.'
                    if on_attempt:await on_attempt()
                    providers._count_request(model)
                    response=await client.post('/api/chat',json=payload)
                    if response.status_code>=400:
                        message=str(response.json().get('error',''))
                        category='local_memory' if any(word in message.lower() for word in ('memory','allocate','out of')) else 'model_not_found' if response.status_code==404 else 'local_failure'
                        raise providers.ProviderError(category,'Ollama: '+message[:200],model,attempts=1)
                    data=response.json();text=(data.get('message') or {}).get('content','').strip()
                    if not text:raise providers.ProviderError('empty_response','Local model returned no final answer within output limit',model,attempts=1)
                    usage={'promptTokenCount':data.get('prompt_eval_count',0),'candidatesTokenCount':data.get('eval_count',0),
                        'totalTokenCount':data.get('prompt_eval_count',0)+data.get('eval_count',0),'provider':'ollama','load_duration_ms':data.get('load_duration',0)/1e6,
                        'generation_duration_ms':data.get('eval_duration',0)/1e6,'speech':audio,'external_api_expenditure':0}
                    try:
                        resident=(await client.get('/api/ps')).json().get('models',[])
                        measured=next((row for row in resident if row['name']==model.removeprefix('ollama:')),None)
                    except (httpx.HTTPError,ValueError):measured=None
                    usage['model_resident_bytes']=measured.get('size') if measured else None
                    usage['accelerator_allocated_bytes']=measured.get('size_vram') if measured else None
                    usage['hardware']=hardware
                    usage['context_tokens']=payload['options']['num_ctx']
                    usage['local_compute_note']='Local compute, energy and memory are consumed; only external API expenditure is zero'
                    latency=(time.perf_counter()-started)*1000;providers.record_success(model,latency,['image'] if images else ['audio'] if audio else ['text'])
                    CACHE['resident']={model.removeprefix('ollama:')}
                    return {'text':text,'usage':usage,'model':model,'cost':0.0,'attempts':1,'latency_ms':round(latency,2),'finish_reason':'MAX_TOKENS' if data.get('done_reason')=='length' else 'STOP','provider':'ollama'}
    except (httpx.HTTPError,TimeoutError) as error:
        category='timeout' if isinstance(error,(httpx.TimeoutException,TimeoutError)) else 'network'
        failure=providers.ProviderError(category,'Local inference '+category,model,attempts=1)
        providers.record_failure(model,failure);raise failure
    except providers.ProviderError as error:
        providers.record_failure(model,error);raise
