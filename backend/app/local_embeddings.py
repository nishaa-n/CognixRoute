"""Content/digest-cached local semantic vectors; selected-document scope never changes."""
import hashlib,time
import httpx
import numpy as np
from .local_provider import base_url
from .local_scheduler import sync_slot
_CACHE={}
_MODEL={"at":0}
_HTTP=None
_HTTP_BASE=None

def scores(query,texts):
    from . import providers
    if providers.PROVIDER_MODE.get()=="GEMINI_ONLY":return None
    if not texts or len(texts)>128:return None
    global _HTTP,_HTTP_BASE
    inputs=['search_query: '+query]+['search_document: '+text[:10000] for text in texts]
    def keys_for(row):return [row['digest']+hashlib.sha256(text.encode()).hexdigest() for text in inputs]
    def result(keys):return [max(0,min(1,float(_CACHE[key]@_CACHE[keys[0]]))) for key in keys[1:]],'local Nomic embeddings + lexical fusion'
    try:
        row=_MODEL.get('row') if time.time()-_MODEL['at']<300 else None
        if row:
            keys=keys_for(row)
            if all(key in _CACHE for key in keys):return result(keys)
        with sync_slot():
            url=base_url()
            if _HTTP is None or _HTTP.is_closed or _HTTP_BASE!=url:
                _HTTP=httpx.Client(base_url=url,timeout=5);_HTTP_BASE=url
            client=_HTTP
            if row is None:
                models=client.get('/api/tags').json()['models'];row=next((m for m in models if m['name'].split(':')[0]=='nomic-embed-text'),None)
                _MODEL.update(at=time.time(),row=row)
            if not row:return None
            keys=keys_for(row)
            missing=list(dict.fromkeys((key,text) for key,text in zip(keys,inputs) if key not in _CACHE))
            if missing:
                for loaded in client.get('/api/ps').json().get('models',[]):
                    if loaded['name']!=row['name']:client.post('/api/generate',json={'model':loaded['name'],'keep_alive':0}).raise_for_status()
                response=client.post('/api/embed',json={'model':row['name'],'input':[t for k,t in missing],'keep_alive':0,'truncate':False});response.raise_for_status()
                vectors=response.json()['embeddings']
                if len(vectors)!=len(missing):raise ValueError('Embedding batch size mismatch')
                for (key,text),values in zip(missing,vectors):
                    vector=np.asarray(values,dtype=float);length=np.linalg.norm(vector)
                    if not length or not np.isfinite(vector).all():raise ValueError('Invalid embedding')
                    _CACHE[key]=vector/length
                while len(_CACHE)>4096:_CACHE.pop(next(iter(_CACHE)))
            return result(keys)
    except (httpx.HTTPError,KeyError,ValueError,BlockingIOError,StopIteration):return None
