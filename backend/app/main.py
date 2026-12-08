import asyncio
import io
import json
import os
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from .configuration import load_environment

load_environment()
from fastapi import FastAPI, File, HTTPException, UploadFile, Request as HTTPRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from . import benchmarks, intent, learning, providers, routing, storage, tools, currency, custom_datasets
from .dataset_api import router as dataset_router
from .execution import ENGINE_VERSION, Execution
from .schemas import Request
from . import component_health, learning_monitor

ACTIVE, TASKS, RATE, RUN_OWNERS = {}, {}, defaultdict(deque), {}
LEARN = {}
VERSION = "0.3.0"


def tool_self_test():
    details = tools.functional_self_test(details=True)
    res = {k: v["ok"] for k,v in details.items()}
    started = time.perf_counter()
    try:
        id = storage.ingest("__selftest__.txt", [(1, "Self test. The retention target is 30 days.")])
        hits = storage.retrieve("retention target", [id])
        storage.delete_document(id)
        res["retriever"] = bool(hits) and "30 days" in hits[0]["text"]
    except Exception:
        res["retriever"] = False
    details["retriever"] = {"ok": res["retriever"], "at": time.time(), "latency_ms": round((time.perf_counter()-started)*1000, 4), "test": "ingest, retrieve known retention target, delete temporary document", "external_api_calls": 0}
    storage.set_config("tool_health", details)
    return res


@asynccontextmanager
async def lifespan(app):
    storage.init()
    from .auth import ensure_tables as ensure_auth_tables
    ensure_auth_tables()
    providers.reload_env()
    from .training_bootstrap import initialize
    initialize()
    model=intent.model_info()
    if model.get("loaded") and storage.config("loaded_classifier_sha")!=model.get("dataset_sha256"):
        from .activity import log
        log("training","Loaded trained request classifier",{k:model.get(k) for k in ("model_version","training_date","training_samples","evaluation_samples","heldout")})
        storage.set_config("loaded_classifier_sha",model["dataset_sha256"])
    from . import local_provider
    await providers.cloud_providers.discover()
    await local_provider.refresh()
    await local_provider.preload_light()
    tool_self_test()
    storage.purge_old_traces(storage.settings().get("retention_days", 30))
    monitor = asyncio.create_task(component_health.monitor())
    yield
    monitor.cancel()
    await asyncio.gather(monitor, return_exceptions=True)
    loop = asyncio.get_running_loop()
    local_tasks = [t for t in TASKS.values() if t.get_loop() is loop]
    for t in local_tasks:
        t.cancel()
    if local_tasks:
        await asyncio.gather(*local_tasks, return_exceptions=True)
    ACTIVE.clear()
    TASKS.clear()
    RUN_OWNERS.clear()
    if providers.client:
        await providers.client.aclose()
    if providers.cloud_providers.CLIENT:
        await providers.cloud_providers.CLIENT.aclose()
        providers.cloud_providers.CLIENT=None
    await local_provider.close()


app = FastAPI(title="CognixRoute API", description="Cognitive Intelligence and Execution. Self-Optimizing Adaptive AI Inference Architecture.", version=VERSION, lifespan=lifespan)
app.include_router(dataset_router)
from .activity_api import router as activity_router
app.include_router(activity_router)
from .feedback import router as feedback_router
app.include_router(feedback_router)
from .auth.router import router as auth_router, resolve_request_user
from .auth.context import current_owner, reset_current_owner, set_current_owner
app.include_router(auth_router)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
                   allow_credentials=True, allow_methods=["GET", "POST", "DELETE", "PATCH", "PUT"], allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Auth-Token", "X-Test-Rate-Token", "X-Test-Bucket"])


@app.middleware("http")
async def security(request, call_next):
    owner_token = None
    if request.url.path.startswith("/api"):
        path=request.url.path
        host=request.client.host if request.client else "unknown"
        rate_secret=os.getenv("NEUROROUTE_TEST_RATE_SECRET","")
        import secrets
        if rate_secret and storage.DATA.resolve() != (Path(__file__).resolve().parents[2] / "data").resolve():
            if secrets.compare_digest(request.headers.get("X-Test-Rate-Token",""), rate_secret):
                host=f"{host}:test:{request.headers.get('X-Test-Bucket','e2e')[:40]}"
        now=time.monotonic()
        q=RATE[host]
        while q and now-q[0]>60:q.popleft()
        if len(q)>=240:return Response("Rate limit exceeded",status_code=429)
        q.append(now)
        if request.method not in ("GET","HEAD","OPTIONS"):
            from .auth.router import _safe_origin
            origin=request.headers.get("origin")
            if (origin and not _safe_origin(origin)) or request.headers.get("sec-fetch-site")=="cross-site":
                return Response("Untrusted request origin",status_code=403)
        if path in ("/api/auth/login","/api/auth/register","/api/auth/forgot-password") and request.method=="POST":
            attempts=RATE["auth:"+host]
            while attempts and now-attempts[0]>60:attempts.popleft()
            if len(attempts)>=12:return Response("Too many authentication attempts; try again shortly",status_code=429,headers={"Retry-After":"60"})
            attempts.append(now)
        auth_user=resolve_request_user(request)
        public=path.startswith("/api/auth/") or path=="/api/health" or request.method=="OPTIONS"
        service_key=os.getenv("NEUROROUTE_ACCESS_TOKEN")
        trusted_service=bool(service_key and secrets.compare_digest(request.headers.get("X-API-Key",""),service_key))
        if not public and not auth_user and not trusted_service:
            return Response('Authentication required',status_code=401,headers={"Cache-Control":"no-store"})
        if auth_user and auth_user.get('is_guest') and not public:
            # Guests are real cookie-authenticated principals, never an authentication bypass.
            mutation=request.method not in ('GET','HEAD','OPTIONS')
            allowed=path in ('/api/runs','/api/benchmarks','/api/benchmarks/estimate','/api/settings','/api/provider-mode') or bool(re.fullmatch(r'/api/(runs|benchmarks)/[^/]+/cancel',path))
            if mutation and not allowed:
                return Response('Demo workspaces allow Sandbox inference and benchmarks only',status_code=403)
            if request.query_params.get('mode') not in (None,'sandbox') or request.query_params.get('force')=='true':
                return Response('Demo workspaces are Sandbox only; Live API usage is disabled',status_code=403)
            if mutation:
                try:payload=await request.json()
                except (ValueError,TypeError):payload={}
                if path in ('/api/runs','/api/benchmarks','/api/benchmarks/estimate') and (not isinstance(payload,dict) or payload.get('mode')!='sandbox'):
                    return Response('Demo workspaces are Sandbox only; Live API usage is disabled',status_code=403)
                if isinstance(payload,dict) and payload.get('mode') not in (None,'sandbox'):
                    return Response('Demo workspaces are Sandbox only; Live API usage is disabled',status_code=403)
        owner_token=set_current_owner(auth_user["id"] if auth_user else None)
    try:
        response=await call_next(request)
    finally:
        if owner_token is not None:reset_current_owner(owner_token)
    if request.url.path.startswith("/api"):response.headers["Cache-Control"]="no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def get_mode(mode):
    if mode not in ("live", "sandbox"):
        raise HTTPException(422, "Invalid mode")
    return mode


# ------------------------------------------------------------------ health & provider config
@app.get("/api/health")
def health():
    return {"status": "ok", "version": VERSION, "engine": ENGINE_VERSION, "deployment": "single-user local; set NEUROROUTE_ACCESS_TOKEN before external exposure"}


@app.get("/api/providers/status")
def provider_status():
    return {"key_configured": bool(os.getenv("GEMINI_API_KEY")), "key_fingerprint": providers.key_fingerprint(),
            "env_file": str(providers.ENV_FILE), "env_exists": providers.ENV_FILE.is_file(),
            "key_source": "project configuration or process environment",
            "providers": providers.cloud_providers.summaries(), "free_tier_only":providers.cloud_providers.strict(),
            "models": providers.registry_models(), "shared_models": _shared_models(),
            "discovery": storage.config("model_discovery"), "pricing_file": str(providers.PRICING_FILE.name)}


def _shared_models():
    seen = {}
    for t in providers.TIERS:
        m = providers.model_id(t)
        if m:
            seen.setdefault(m, []).append(t)
    return {m: ts for m, ts in seen.items() if len(ts) > 1}


@app.post("/api/providers/reload")
async def provider_reload():
    r = providers.reload_env()
    await providers.cloud_providers.discover(force=True)
    return {"key_configured": r["key_configured"], "changed": r["changed"], "key_fingerprint": r["fingerprint"]}


@app.get("/api/providers/catalog")
async def cloud_catalog(force: bool=False):
    await providers.cloud_providers.discover(force)
    return {"providers":providers.cloud_providers.summaries(),"models":[{"id":m,"capabilities":providers.capabilities(m),"health":providers.model_health(m)} for m in providers.all_models() if providers.provider_name(m) in providers.cloud_providers.BASES]}


@app.get("/api/providers/models")
async def provider_models(force: bool = False):
    r = await providers.discover_models(force)
    configured = set(providers.all_models())
    for m in r.get("models", []):
        m["configured"] = m["id"] in configured
    r["configured_missing"] = sorted(configured - {m["id"] for m in r.get("models", [])}) if r.get("ok") else []
    return r


class ProviderModeRequest(BaseModel):
    provider_mode: str = Field("HYBRID_FREE",pattern="^(HYBRID_FREE|LOCAL_ONLY|GEMINI_ONLY)$")

def _provider_mode_key():
    owner = current_owner()
    return "provider_mode" if owner == "__local__" else f"provider_mode:user:{owner}"


@app.get("/api/providers/mode")
def provider_mode_status():
    return {"provider_mode": storage.config(_provider_mode_key(), storage.config("provider_mode", "HYBRID_FREE"))}

@app.post("/api/providers/mode")
def provider_mode_update(body:ProviderModeRequest):
    storage.set_config(_provider_mode_key(), body.provider_mode)
    return {"provider_mode":body.provider_mode}


@app.get("/api/providers/local")
async def local_status():
    from . import local_provider
    return {"discovery":await local_provider.refresh(),"context_tokens":int(os.getenv("OLLAMA_CONTEXT","4096")),"scheduling":"sequential", "external_api_expenditure":0, "hardware":local_provider.CACHE.get("hardware")}


# ------------------------------------------------------------------ registry
NAMES = {"light": "Light language model", "medium": "Medium language model", "advanced": "Advanced language model",
         "verifier": "Verifier language model", "calculator": "Calculator", "conversion": "Unit conversion", "retriever": "Retriever",
         "csv": "CSV analysis", "metadata": "Metadata extraction",
}
OPS = {"light": ["synthesize", "llm_extract", "classify", "audio"], "medium": ["synthesize", "llm_extract", "audio"],
       "advanced": ["synthesize", "audio"], "verifier": ["verify_model"],
       "calculator": ["arithmetic", "scientific", "percentage", "simple_interest", "compound_interest", "loan_emi", "discount", "percent_change",
                      "profit_loss", "statistics", "binomial_probability", "algebra", "symbolic", "date_time", "text_processing", "document_calculation"],
       "conversion": ["length", "mass", "time", "temperature", "area", "volume", "speed", "data", "energy", "pressure", "power"],
       "retriever": ["hybrid BM25 + hashed-vector retrieval", "citations"], "csv": ["profile", "aggregates", "grouped totals", "filters", "missing values"],
       "metadata": ["file type/size", "PDF pages", "CSV shape", "WAV duration"],
}


def registry_rows(mode="live"):
    disabled = routing.disabled()
    th = storage.config("tool_health", {}) or {}
    rows = []
    for t in providers.TIERS:
        resolved = component_health.resolve(t, mode)
        m = resolved["model"]
        h = providers.model_health(m) if m and mode != "sandbox" else {}
        avail, why = routing.component_available(t, mode)
        rows.append({"id": t, "name": NAMES[t], "kind": "model", "provider": "Deterministic fixture" if mode == "sandbox" else "Ollama · local" if (m or "").startswith("ollama:") else providers.provider_name(m).title(),
                     "model": "sandbox-fixture" if mode == "sandbox" else m or None, "fallbacks": providers.fallback_models(t),
                     "enabled": t not in disabled, "attemptable": avail,
                     "available": resolved["available"],
                     "primary_model": providers.model_id(t), "primary_health": resolved["primary_health"],
                     "fallback_active": resolved["fallback_active"], "functional_test": resolved["functional_test"],
                     "local_validation":{model:check for model,check in (storage.config("component_checks",{}) or {}).get(t,{}).items() if model.startswith("ollama:")},
                     "status": resolved["status"],
                     "reason": resolved["reason"], "recovery_at": resolved["recovery_at"], "operations": OPS[t], "modalities": [x for x in (h.get("capabilities") or {}).get("modalities", []) if x not in ("image","vision")] if m else [],
                     "health": h, "pricing": providers.price(m) if m else None, "pricing_status": "sourced list price" if m and providers.price(m) else "unavailable",
                     "shared_with": [x for x in providers.TIERS if x != t and component_health.resolve(x, mode)["model"] == m and m],
                     "configuration": f"GEMINI_{t.upper()}_MODEL"})
    for t in routing.TOOLS:
        avail, why = routing.component_available(t, mode)
        hist = storage.learning(mode)
        rows.append({"id": t, "name": NAMES[t], "kind": "tool", "provider": "Local deterministic tool", "model": None, "enabled": t not in disabled,
                     "available": avail, "status": "available" if avail else "unavailable", "reason": why, "operations": OPS[t], "modalities": ["text"],
                     "health": {"last_test": th.get(t), "functional_test": th.get(t, {}).get("ok")}, "pricing": {"external_api_cost": 0},
                     "pricing_status": "zero external API charge (local compute not metered)"})
    return rows


@app.post("/api/providers/recover")
async def recover_models():
    return await component_health.discover_operational()


@app.get("/api/registry")
def registry(mode: str = "live", provider_mode: str = "HYBRID_FREE"):
    if provider_mode not in ("HYBRID_FREE","LOCAL_ONLY","GEMINI_ONLY"):raise HTTPException(400,"Invalid provider mode")
    token=providers.PROVIDER_MODE.set(provider_mode)
    try:return registry_rows(get_mode(mode))
    finally:providers.PROVIDER_MODE.reset(token)


class Toggle(BaseModel):
    enabled: bool


@app.patch("/api/registry/{component}")
def toggle(component: str, body: Toggle):
    if component not in routing.COMPONENTS:
        raise HTTPException(404, "Unknown component")
    d = set(storage.config("disabled", []) or [])
    d.discard(component) if body.enabled else d.add(component)
    storage.set_config("disabled", sorted(d))
    return {"ok": True, "disabled": sorted(d)}


@app.post("/api/registry/{component}/test")
async def connection(component: str, mode: str = "live", force: bool = False, provider_mode: str = "HYBRID_FREE"):
    if provider_mode not in ("HYBRID_FREE","LOCAL_ONLY","GEMINI_ONLY"):raise HTTPException(400,"Invalid provider mode")
    token=providers.PROVIDER_MODE.set(provider_mode)
    try:return await _connection(component,mode,force)
    finally:providers.PROVIDER_MODE.reset(token)


async def _connection(component: str, mode: str = "live", force: bool = False):
    get_mode(mode)
    if component in routing.TOOLS:
        res = tool_self_test()
        return {"ok": res.get(component, False), "test": "functional input/output check", "all": res}
    if component not in providers.TIERS:
        raise HTTPException(404, "Unknown component")
    if mode == "sandbox":
        return {"ok": True, "model": "sandbox-fixture", "note": "sandbox fixture; no provider call"}
    m = providers.model_id(component)
    if not m:
        raise HTTPException(400, f"GEMINI_{component.upper()}_MODEL not configured")
    return await component_health.test_component(component, force)


# ------------------------------------------------------------------ planning & runs
@app.post("/api/plan")
def preview(req: Request):
    try:
        a = intent.classify(req.prompt, _att_meta(req.attachment_ids), bool(req.document_ids), len(storage.document_ids()))
        p, c = routing.plan(req, a)
        return {"analysis": a, "selected": p, "candidates": c}
    except routing.NoFeasibleRoute as e:
        raise HTTPException(400, {"message": str(e), "rejected": e.rejected})


def _att_meta(ids):
    out = []
    owner = current_owner()
    with storage.db() as c:
        for i in ids:
            r = c.execute("SELECT name, mime FROM attachments WHERE id=? AND COALESCE(owner_id,'__local__')=?", (i, owner)).fetchone()
            if r:
                out.append({"name": r["name"], "mime": r["mime"]})
    return out


@app.post("/api/runs", status_code=202)
async def start(req: Request):
    if any(str(a.get("mime","")).startswith("image/") for a in _att_meta(req.attachment_ids)):
        raise HTTPException(400,"Image inference has been removed. Existing image files remain preserved in history.")
    if sum(not t.done() for t in TASKS.values()) >= 4:
        raise HTTPException(429, "Maximum concurrent executions reached")
    if req.conversation_id:
        previous=[t for t in reversed(storage.traces(req.mode,500)) if t.get('conversation_id')==req.conversation_id and not t.get('baseline') and t.get('status') not in ('queued','running','starting')]
        if previous:
            req.history=[{'role':role,'content':text[:16000]} for t in previous for role,text in (('user',t.get('prompt','')),('assistant',t.get('answer',''))) if text][-40:]
    e = Execution(req)
    ACTIVE[e.id] = e
    RUN_OWNERS[e.id] = current_owner()
    TASKS[e.id] = asyncio.create_task(e.run())
    for k in [k for k, t in TASKS.items() if t.done()][:-50]:
        TASKS.pop(k, None)
        ACTIVE.pop(k, None)
        RUN_OWNERS.pop(k, None)
    return {"id": e.id, "client_request_id": req.client_request_id}


@app.get("/api/runs")
def list_runs(mode: str = "live", status: str | None = None, complexity: str | None = None, component: str | None = None,
              q: str | None = None, since: str | None = None, include_legacy: bool = True):
    rows = storage.traces(get_mode(mode))
    if status:
        rows = [t for t in rows if t.get("status") == status]
    if complexity:
        rows = [t for t in rows if (t.get("analysis") or {}).get("complexity", (t.get("analysis") or {}).get("category")) == complexity]
    if component:
        rows = [t for t in rows if any(n.get("component") == component for p in t.get("plans", []) for n in p.get("nodes", []))]
    if q:
        rows = [t for t in rows if q.lower() in (t.get("prompt") or "").lower() or t["id"].startswith(q)]
    if since:
        rows = [t for t in rows if (t.get("created") or "") >= since]
    if not include_legacy:
        rows = [t for t in rows if not t.get("legacy")]
    return [{k: v for k, v in t.items() if k != "events"} for t in rows]


@app.get("/api/runs/{id}")
def read_run(id: str):
    t = storage.trace(id)
    if not t:
        raise HTTPException(404, "Trace not found")
    return t


@app.get("/api/runs/{id}/events")
async def events(id: str):
    e = ACTIVE.get(id)
    if not e or RUN_OWNERS.get(id, "__local__") != current_owner():
        raise HTTPException(404, "Execution not active; retrieve the persisted trace instead")

    async def stream():
        cursor = 0
        while True:
            while cursor < len(e.trace["events"]):
                item = e.trace["events"][cursor]
                cursor += 1
                yield "data: " + json.dumps(item, default=str) + "\n\n"
                if item["event"] == "done":
                    return
            await asyncio.sleep(0.05)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/runs/{id}/cancel")
async def cancel(id: str):
    if id not in ACTIVE or RUN_OWNERS.get(id, "__local__") != current_owner():
        raise HTTPException(404, "Execution not active")
    ACTIVE[id].cancelled = True
    task = TASKS.get(id)
    if task and not task.done():
        task.cancel()
    return {"ok": True, "note": "No further operations will start. A provider request already in flight may still be processed by the provider."}


@app.get("/api/metrics")
def metrics(mode: str = "live", include_legacy: bool = False):
    rows = [t for t in storage.traces(get_mode(mode), 2000) if include_legacy or not t.get("legacy")]
    legacy = sum(1 for t in storage.traces(mode, 2000) if t.get("legacy"))
    n = len(rows)
    ok = [t for t in rows if t.get("status") == "completed"]
    failed = [t for t in rows if t.get("status") in ("failed", "error", "no_feasible_route", "stopped")]
    lat = sorted(t["duration_ms"] for t in rows)
    okl = sorted(t["duration_ms"] for t in ok)
    pct = lambda v, q: benchmarks.percentile(v, q) if v else None
    costs = [t.get("cost") for t in rows]
    usage_m, usage_t = {}, {}
    for t in rows:
        for m in t.get("models_used", []):
            usage_m[m] = usage_m.get(m, 0) + 1
        for x in t.get("tools_used", []):
            usage_t[x] = usage_t.get(x, 0) + 1
    return {
        "mode": mode, "attempted": n, "successful": len(ok), "failed": len(failed), "legacy_excluded": 0 if include_legacy else legacy,
        "verified": sum(1 for t in rows if (t.get("confidence") or {}).get("verified")),
        "success_rate": round(len(ok) / n, 4) if n else None,
        "escalation_rate": round(sum(1 for t in rows if t.get("escalations")) / n, 4) if n else None,
        "mean_latency_ms": round(sum(lat) / n, 2) if n else None, "median_latency_ms": pct(lat, 0.5), "p95_latency_ms": pct(lat, 0.95),
        "successful_mean_latency_ms": round(sum(okl) / len(okl), 2) if okl else None, "successful_median_latency_ms": pct(okl, 0.5),
        "tokens": sum(t.get("tokens", 0) for t in rows),
        "estimated_cost_usd": sum(c for c in costs if c is not None) if n and all(c is not None for c in costs) else None,
        "known_cost_usd": sum(c for c in costs if c is not None) if n else None,
        "cost_complete": n > 0 and all(c is not None for c in costs),
        "model_usage": usage_m, "tool_usage": usage_t,
        "local_only": sum(1 for t in rows if t.get("provider_attempts", t.get("model_calls", 0)) == 0 and t.get("status") == "completed"),
    }


# ------------------------------------------------------------------ files & knowledge
MAX_UPLOAD = 8 * 1024 * 1024


@app.get("/api/documents")
def documents():
    return storage.documents()


@app.post("/api/uploads")
async def upload(file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Maximum upload size is 8 MB")
    name = "".join(ch for ch in Path((file.filename or "upload").replace("\\", "/")).name if ch.isalnum() or ch in "._- ")[:120] or "upload"
    ext = Path(name).suffix.lower()
    if ext in (".png",".jpg",".jpeg",".webp",".gif",".bmp",".tiff",".tif",".heic",".avif") or (file.content_type or "").startswith("image/"):
        raise HTTPException(400,"Image uploads and image inference have been removed")
    try:
        if ext in (".txt", ".pdf", ".md", ".docx", ".xlsx", ".json"):
            from .documents import extract
            pages,meta,mime=extract(name,raw)
            did=storage.ingest(name,pages,len(raw),raw,meta,mime)
            from .activity import log
            log("document","Uploaded "+name,{"document_id":did,"metadata":meta})
            return {"kind":"document","id":did,"name":name,"metadata":meta}
        mime = benchmarks.MIME.get(ext) or {".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext)
        if not mime:
            raise ValueError("Unsupported type; use PDF, TXT, CSV, PNG, JPG, MP3, WAV")
        if ext == ".png" and not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG")
        if ext in (".jpg", ".jpeg") and not raw.startswith(b"\xff\xd8\xff"):
            raise ValueError("Invalid JPEG")
        if mime.startswith("image/"):
            from PIL import Image
            try:
                with Image.open(io.BytesIO(raw)) as image:image.verify()
            except Exception:raise ValueError("Invalid or corrupted image")
        if ext == ".wav" and not (raw.startswith(b"RIFF") and raw[8:12] == b"WAVE"):
            raise ValueError("Invalid WAV")
        if ext == ".wav":
            import wave
            with wave.open(io.BytesIO(raw)) as recording:
                if recording.getnframes()==0:raise ValueError("Audio recording has no samples")
        if ext == ".mp3" and not (raw.startswith(b"ID3") or raw[:1] == b"\xff"):
            raise ValueError("Invalid MP3")
        if ext == ".csv":
            tools.csv_stats(raw.decode("utf-8-sig"))
        aid = uuid.uuid4().hex
        with storage.db() as c:
            c.execute("INSERT INTO attachments(id,name,mime,payload,created,owner_id) VALUES(?,?,?,?,datetime('now'),?)", (aid, name, mime, raw, current_owner()))
        return {"kind": "attachment", "id": aid, "name": name, "mime": mime, "metadata": tools.metadata(name, mime, raw)}
    except Exception as e:
        raise HTTPException(400, str(e) if isinstance(e, (ValueError, UnicodeError)) else "File could not be processed")


@app.get("/api/documents/{id}/preview")
def document_preview(id: str):
    with storage.db() as c:r=c.execute("SELECT name,payload FROM documents WHERE id=? AND COALESCE(owner_id,'__local__')=?",(id,current_owner())).fetchone()
    if not r:raise HTTPException(404,"Document not found")
    return {"name":r["name"],"chunks":json.loads(r["payload"])}


@app.get("/api/documents/{id}/download")
def document_download(id: str):
    with storage.db() as c:r=c.execute("SELECT d.name,f.raw,f.mime FROM documents d JOIN document_files f ON d.id=f.id WHERE d.id=? AND COALESCE(d.owner_id,'__local__')=?",(id,current_owner())).fetchone()
    if not r:raise HTTPException(404,"Original bytes are unavailable for this legacy document; re-upload to retain the original")
    from urllib.parse import quote
    return Response(r["raw"],media_type=r["mime"],headers={"Content-Disposition":"attachment; filename*=UTF-8''"+quote(r["name"])})


class DocumentRename(BaseModel):
    name: str = Field(min_length=1,max_length=120)


@app.patch("/api/documents/{id}")
def document_rename(id: str, body: DocumentRename):
    name=Path(body.name.replace("\\","/")).name
    with storage.db() as c:
        if not c.execute("UPDATE documents SET name=? WHERE id=? AND COALESCE(owner_id,'__local__')=?",(name,id,current_owner())).rowcount:raise HTTPException(404,"Document not found")
        r=c.execute("SELECT metadata FROM document_files WHERE id=?",(id,)).fetchone()
        if r:
            meta=json.loads(r[0]);meta['filename']=name;c.execute("UPDATE document_files SET metadata=? WHERE id=?",(json.dumps(meta),id))
    return {"ok":True}


@app.post("/api/documents/{id}/reindex")
def document_reindex(id: str):
    with storage.db() as c:r=c.execute("SELECT d.name,f.raw FROM documents d JOIN document_files f ON d.id=f.id WHERE d.id=? AND COALESCE(d.owner_id,'__local__')=?",(id,current_owner())).fetchone()
    if not r:raise HTTPException(404,"Original bytes unavailable; re-upload this legacy document")
    from .documents import extract
    try:pages,meta,mime=extract(r["name"],r["raw"])
    except ValueError as e:raise HTTPException(400,str(e))
    with storage.db() as c:c.execute("UPDATE documents SET payload=? WHERE id=? AND COALESCE(owner_id,'__local__')=?",(json.dumps(storage.chunk_pages(pages)),id,current_owner()))
    return {"ok":True}


@app.delete("/api/documents/{id}")
def delete_document(id: str):
    if not storage.delete_document(id):
        raise HTTPException(404, "Document not found")
    return {"ok": True, "note": "Document and its index entries were removed"}


@app.get("/api/attachments/{id}/metadata")
def attachment_metadata(id:str):
    with storage.db() as c:r=c.execute("SELECT name,mime,payload FROM attachments WHERE id=? AND COALESCE(owner_id,'__local__')=?",(id,current_owner())).fetchone()
    if not r:raise HTTPException(404,"Attachment is no longer available")
    return {"id":id,"name":r["name"],"mime":r["mime"],"metadata":tools.metadata(r["name"],r["mime"],r["payload"])}


@app.delete("/api/attachments/{id}")
def delete_attachment(id: str):
    with storage.db() as c:
        c.execute("DELETE FROM attachments WHERE id=? AND COALESCE(owner_id,'__local__')=?", (id, current_owner()))
    return {"ok": True}


class Retrieval(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    ids: list[str] = Field(max_length=8)
    k: int = Field(5, ge=1, le=12)


@app.post("/api/retrieve")
def retrieval(body: Retrieval):
    try:
        return storage.retrieve(body.query, body.ids or storage.document_ids(), body.k)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ learning
@app.get("/api/intent-model")
def intent_model():
    info = intent.model_info()
    rep = Path(__file__).resolve().parents[2] / "docs" / "results" / "intent_training_report.json"
    if rep.exists():
        r = json.loads(rep.read_text())
        info["report"] = {k: r[k] for k in ("examples", "families", "validation_trials", "selected_C", "heldout_test", "per_class", "misclassified_count",
                                             "pure_python_parity_with_sklearn", "confusion_matrix") if k in r}
    return info


@app.get("/api/learning")
def learning_stats(mode: str = "live"):
    return storage.learning(get_mode(mode))


@app.get("/api/learning/status")
def learning_status(mode: str = "live", provider_mode: str = "HYBRID_FREE"):
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    s = learning.status(get_mode(mode),provider_mode)
    for field in ("candidate","active"):
        if s.get(field) and s[field].get("provider_mode","HYBRID_FREE")!=provider_mode:s[field]=None
    s["job"] = {k: v for k, v in LEARN.get(current_owner()+":"+mode, {}).items() if k != "task"}
    return s


@app.get("/api/learning/experimental/status")
def experimental_candidate_status():
    from .experimental_routing import status
    return status()


@app.post("/api/learning/experimental/activate")
def experimental_candidate_activate():
    from .experimental_routing import status
    raise HTTPException(409,{"message":"Candidate is provisional; production activation remains blocked.","gates":status()})


@app.get("/api/learning/monitor")
def learning_monitor_snapshot(mode: str="live",provider_mode: str="HYBRID_FREE"):
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    return learning_monitor.snapshot(get_mode(mode),provider_mode)


@app.get("/api/learning/events")
async def learning_events(request: HTTPRequest,mode: str="live",provider_mode: str="HYBRID_FREE"):
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    get_mode(mode)
    from .auth.router import extract_session_token
    from .auth.service import get_user_by_token
    cookie=extract_session_token(request)
    owner=current_owner()
    def connected():
        user=get_user_by_token(cookie) if cookie else None
        return bool(user and user['id']==owner) if cookie else owner=='__local__'
    return StreamingResponse(learning_monitor.events(mode,provider_mode,connected),media_type="text/event-stream",headers={"Cache-Control":"no-cache, no-store","X-Accel-Buffering":"no"})


@app.get("/api/learning/observations")
def learning_export(mode: str = "live"):
    return storage.observations(get_mode(mode))


@app.delete("/api/learning")
def reset_learning(mode: str = "live", confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Pass confirm=true to delete observations")
    with storage.db() as c:
        c.execute("DELETE FROM observations_v2 WHERE mode=? AND owner_id=?", (get_mode(mode),current_owner()))
    return {"ok": True}


@app.post("/api/learning/collect", status_code=202)
async def learning_collect(mode: str = "sandbox", limit: int | None = None, provider_mode: str = "HYBRID_FREE"):
    get_mode(mode)
    if LEARN.get(current_owner()+":"+mode, {}).get("status") == "running":
        raise HTTPException(409, "Collection already running")
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    learning_monitor.start(mode,provider_mode,"collect")
    job = {"status": "running", "done": 0, "total": 0, "started": time.time()}
    LEARN[current_owner()+":"+mode] = job

    async def go():
        try:
            r = await learning.collect(mode, limit=limit, on_progress=lambda d, t: (job.update(done=d, total=t),learning_monitor.progress(mode,provider_mode,"collect",d,t)), cancel=lambda: job.get("cancel", False),provider_mode=provider_mode)
            job.update(status="completed", rows=len(r["rows"]))
            learning_monitor.finish(mode,provider_mode,"collect",r)
        except asyncio.CancelledError:
            learning_monitor.fail(mode,provider_mode,"collect",ValueError("Collection interrupted by backend shutdown"),True)
            raise
        except Exception as e:
            job.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
            learning_monitor.fail(mode,provider_mode,"collect",e)

    job["task"] = asyncio.create_task(go())
    TASKS["learn-"+current_owner()+":"+mode] = job["task"]
    RUN_OWNERS["learn-"+current_owner()+":"+mode]=current_owner()
    return {"ok": True}


@app.post("/api/learning/fit")
def learning_fit(mode: str="sandbox",provider_mode: str="HYBRID_FREE"):
    get_mode(mode)
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    try:
        with learning_monitor.track(mode,provider_mode,"fit"):
            result=learning.fit(mode,provider_mode)
        learning_monitor.finish(mode,provider_mode,"fit",result)
        return result
    except ValueError as e:
        raise HTTPException(400,str(e))


@app.post("/api/learning/evaluate")
def learning_evaluate(mode: str="sandbox",provider_mode: str="HYBRID_FREE"):
    get_mode(mode)
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    try:
        with learning_monitor.track(mode,provider_mode,"evaluate"):
            result=learning.evaluate(mode,provider_mode)
        learning_monitor.finish(mode,provider_mode,"evaluate",result)
        return result
    except ValueError as e:
        raise HTTPException(400,str(e))


@app.post("/api/learning/activate")
def learning_activate(mode: str="sandbox",provider_mode: str="HYBRID_FREE"):
    get_mode(mode)
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    try:
        with learning_monitor.track(mode,provider_mode,"activate"):
            result=learning.activate(mode,provider_mode=provider_mode)
        learning_monitor.finish(mode,provider_mode,"activate",result)
        return result
    except ValueError as e:
        raise HTTPException(400,str(e))


@app.post("/api/learning/rollback")
def learning_rollback(mode: str = "live"):
    return learning.rollback(get_mode(mode))


@app.post("/api/learning/calibrate")
def learning_calibrate(mode: str="sandbox",provider_mode: str="HYBRID_FREE"):
    get_mode(mode)
    if provider_mode not in learning_monitor.PROFILES:raise HTTPException(422,"Invalid provider profile")
    try:
        with learning_monitor.track(mode,provider_mode,"calibrate"):
            result=learning.calibrate(mode,provider_mode=provider_mode)
        learning_monitor.finish(mode,provider_mode,"calibrate",result)
        return result
    except ValueError as e:
        raise HTTPException(400,str(e))


@app.get("/api/router-policy")
def router_policy(mode: str = "live"):
    return storage.config("router_policy_v3:" + get_mode(mode))


@app.delete("/api/router-policy")
def clear_router_policy(mode: str = "live"):
    storage.set_config("router_policy_v3:" + get_mode(mode), None)
    return {"ok": True}


# ------------------------------------------------------------------ settings
@app.get("/api/settings")
def settings():
    return storage.settings()


@app.patch("/api/settings")
def update_settings(body: dict):
    allowed = set(storage.DEFAULT_SETTINGS) | {"telemetry"}
    if set(body) - allowed:
        raise HTTPException(422, "Unsupported setting: " + ", ".join(sorted(set(body) - allowed)))
    checks = {"memory_mb":lambda v:v is None or 128<=int(v)<=32768, "threshold": lambda v: 0.1 <= float(v) <= 0.99, "profile": lambda v: v in routing.PROFILE_WEIGHTS or v == "custom",
              "model_calls": lambda v: 0 <= int(v) <= 20, "tool_calls": lambda v: 0 <= int(v) <= 40, "seconds": lambda v: 1 <= float(v) <= 300,
              "escalations": lambda v: 0 <= int(v) <= 4, "max_cost": lambda v: v is None or 0 <= float(v) <= 100,
              "mode": lambda v: v in ("live", "sandbox"), "policy": lambda v: v in ("validated", "heuristic"),
              "adaptive_learning": lambda v: isinstance(v, bool), "retention_days": lambda v: 1 <= int(v) <= 3650,
              "theme": lambda v: v in ("dark", "light"), "telemetry": lambda v: isinstance(v, bool)}
    for k, v in body.items():
        try:
            if not checks[k](v):
                raise ValueError
        except (ValueError, TypeError):
            raise HTTPException(422, f"Invalid value for {k}")
    value = {**storage.settings(), **body}
    storage.save_settings(value)
    return value


@app.post("/api/data/purge")
def purge(confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Pass confirm=true to purge all local data")
    owner = current_owner()
    if owner == "__local__":
        if any(not t.done() for t in TASKS.values()):
            raise HTTPException(409, "Cancel active runs before purging data")
        with storage.db() as c:
            for table in ["traces", "documents", "attachments", "observations", "observations_v2", "benchmarks"]:
                c.execute("DELETE FROM " + table)
        for m in ("live", "sandbox"):
            for k in ("router_policy_v3:", "router_policy_candidate_v3:", "collection:", "confidence_calibration:"):
                storage.set_config(k + m, None)
        ACTIVE.clear()
        TASKS.clear()
        RUN_OWNERS.clear()
        benchmarks.RUNS.clear()
        return {"ok": True}
    if any(not t.done() and RUN_OWNERS.get(k) == owner for k, t in TASKS.items()):
        raise HTTPException(409, "Cancel active runs before purging data")
    with storage.db() as c:
        c.execute("DELETE FROM document_files WHERE id IN (SELECT id FROM documents WHERE COALESCE(owner_id,'__local__')=?)", (owner,))
        for table in ("traces", "documents", "attachments", "activity_events"):
            c.execute(f"DELETE FROM {table} WHERE COALESCE(owner_id,'__local__')=?", (owner,))
    storage.set_config(f"settings:user:{owner}", None)
    storage.set_config(f"provider_mode:user:{owner}", None)
    return {"ok": True}


# ------------------------------------------------------------------ benchmarks
class BenchmarkRequest(BaseModel):
    provider_mode: str = Field("HYBRID_FREE",pattern="^(HYBRID_FREE|LOCAL_ONLY|GEMINI_ONLY)$")
    mode: str = "sandbox"
    profile: str = "auto"
    dataset: str = "smoke_v3"
    count: int | None = Field(None, ge=1, le=500)
    categories: list[str] | None = None
    baseline: str = "fixed_medium"
    threshold: float = Field(.85,ge=.1,le=.99)
    max_total_cost: float | None = Field(None,ge=0,le=1000000)
    budget_currency: str = Field("INR",pattern="^(INR|USD)$")
    max_seconds: float = Field(300,ge=2,le=3600)


@app.get("/api/benchmark-datasets")
def benchmark_datasets():
    return {"datasets": benchmarks.datasets(), "baselines": list(routing.BASELINES)}


@app.post("/api/benchmarks/estimate")
def benchmark_estimate(body: BenchmarkRequest):
    try:
        return benchmarks.estimate(body.dataset, body.count, body.categories, body.baseline, body.mode, body.profile, body.provider_mode)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/benchmarks", status_code=202)
async def benchmark(body: BenchmarkRequest):
    get_mode(body.mode)
    if body.baseline not in routing.BASELINES:
        raise HTTPException(422, "Unknown baseline")
    if body.profile not in ("auto", "economy", "speed", "accuracy"):
        raise HTTPException(422, "Unknown profile")
    if any(s["status"] == "running" for s in benchmarks.RUNS.values()):
        raise HTTPException(409, "A benchmark is already running")
    try:
        dataset = benchmarks.load(body.dataset)
        selected = benchmarks.select(dataset["cases"],body.count,body.categories)
        if not selected:raise ValueError("No cases match the selected categories")
        if body.max_seconds < len(selected)*2:raise ValueError("Allow at least one second per pipeline execution")
        if dataset.get("custom") and not custom_datasets.validate(selected,dataset.get("reference_ids",[]))["runnable"]:
            raise ValueError("Correct invalid test cases and missing references before execution")
    except ValueError as e:
        raise HTTPException(400, str(e))
    fx = await currency.refresh()
    try: budget_usd = currency.to_usd(body.max_total_cost,body.budget_currency,fx)
    except ValueError as exc: raise HTTPException(422,str(exc))
    id = uuid.uuid4().hex
    benchmarks.RUNS[id] = {"id": id, "mode": body.mode, "status": "running", "completed": 0, "total": 0, "rows": [], "started": time.time(), "owner": custom_datasets.owner(), "exchange_rate": fx, "dataset_snapshot":dataset}
    RUN_OWNERS["benchmark-"+id]=current_owner()
    TASKS["benchmark-" + id] = asyncio.create_task(benchmarks.run(id, body.mode, body.profile, body.dataset, body.count, body.categories, body.baseline, threshold=body.threshold,max_total_cost_usd=budget_usd,max_seconds=body.max_seconds,fx=fx,provider_mode=body.provider_mode))
    return {"id": id}


@app.get("/api/benchmarks")
def benchmark_list(mode: str = "live"):
    get_mode(mode)
    with storage.db() as c:
        return [benchmarks.display_state(state) for r in c.execute("SELECT payload FROM benchmarks WHERE mode=? ORDER BY rowid DESC LIMIT 50", (mode,)) if (state:=json.loads(r[0])).get("owner",storage.config("benchmark_legacy_owner",custom_datasets.owner())) == custom_datasets.owner()]


@app.get("/api/benchmarks/{id}")
def benchmark_read(id: str):
    if id in benchmarks.RUNS:
        if benchmarks.RUNS[id].get("owner",custom_datasets.owner()) != custom_datasets.owner():raise HTTPException(404,"Benchmark not found")
        return benchmarks.display_state({k: v for k, v in benchmarks.RUNS[id].items() if k != "execution"})
    with storage.db() as c:
        row = c.execute("SELECT payload FROM benchmarks WHERE id=?", (id,)).fetchone()
    if not row:
        raise HTTPException(404, "Benchmark not found")
    state=json.loads(row[0])
    if state.get("owner",storage.config("benchmark_legacy_owner",custom_datasets.owner()))!=custom_datasets.owner():raise HTTPException(404,"Benchmark not found")
    return benchmarks.display_state(state)


@app.get("/api/benchmarks/{id}/export.csv")
def benchmark_csv(id: str, display_currency: str = "INR"):
    if display_currency not in ("INR","USD"):raise HTTPException(422,"Unsupported currency")
    state = currency.report(benchmark_read(id),display_currency)
    return Response(benchmarks.to_csv(state), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=benchmark-{id[:8]}.csv"})


@app.post("/api/benchmarks/{id}/cancel")
async def benchmark_cancel(id: str):
    state = benchmarks.RUNS.get(id)
    if state and state.get("owner",custom_datasets.owner())!=custom_datasets.owner():raise HTTPException(404,"Benchmark not found")
    if not state:
        raise HTTPException(404, "Benchmark not active")
    state["cancelled"] = True
    if "execution" in state:
        state["execution"].cancelled = True
    return {"ok": True}


@app.get('/api/currency')
async def exchange_rate():
    return await currency.refresh()

@app.get('/api/benchmarks/{id}/export.json')
def benchmark_json(id: str, display_currency: str = 'INR'):
    if display_currency not in ('INR','USD'):raise HTTPException(422,'Unsupported currency')
    return currency.report(benchmark_read(id),display_currency)
