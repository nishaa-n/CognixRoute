import os
import tempfile

os.environ["NEUROROUTE_DATA"] = tempfile.mkdtemp(prefix="neuroroute-test-")
for _k in [k for k in os.environ if k.startswith("GEMINI") or k == "MODEL_PRICING_JSON"]:
    del os.environ[_k]
import pytest  # noqa: E402

from backend.app import providers, storage, custom_datasets  # noqa: E402

TABLES = ["traces", "documents", "attachments", "observations", "observations_v2", "config", "benchmarks", "benchmark_datasets", "document_files", "activity_events", "feedback"]


@pytest.fixture(autouse=True)
def clean(monkeypatch,tmp_path,request):
    empty_env=tmp_path/"empty.env"
    empty_env.write_text("")
    monkeypatch.setenv("NEUROROUTE_ENV_FILE",str(empty_env))
    monkeypatch.setattr(providers,"ENV_FILE",empty_env)
    for key in ("NEUROROUTE_ACCESS_TOKEN","GOOGLE_OAUTH_CLIENT_ID","GOOGLE_OAUTH_CLIENT_SECRET","AUTH_SESSION_SECRET"):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.setenv("NEUROROUTE_DISABLE_BOOTSTRAP","1")
    monkeypatch.setenv("FREE_TIER_ONLY","false")
    monkeypatch.delenv("GROQ_API_KEY",raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY",raising=False)
    from backend.app import local_provider, local_embeddings
    monkeypatch.setattr(local_embeddings,"scores",lambda query,texts:None)
    local_provider.CACHE.update(at=0,models={},error="No local models in offline regression tests")
    async def offline_local_discovery():return local_provider.CACHE
    monkeypatch.setattr(local_provider,"refresh",offline_local_discovery)
    for k in [k for k in os.environ if k.startswith("GEMINI")]:
        monkeypatch.delenv(k, raising=False)
    storage.init()
    custom_datasets.ensure()
    with storage.db() as c:
        for t in TABLES:
            c.execute("DELETE FROM " + t)
    # Existing engine/API regression tests use an actual trusted service credential.
    # Auth tests exercise real registration/cookie authentication without this header.
    if request.module.__name__.split('.')[-1] not in ('test_auth','test_auth_security'):
        from fastapi.testclient import TestClient
        original_init=TestClient.__init__
        monkeypatch.setenv("NEUROROUTE_ACCESS_TOKEN","offline-regression-service-key")
        def authenticated_init(self,*args,**kwargs):
            headers=dict(kwargs.get('headers') or {})
            headers.setdefault('X-API-Key','offline-regression-service-key')
            kwargs['headers']=headers
            original_init(self,*args,**kwargs)
        monkeypatch.setattr(TestClient,'__init__',authenticated_init)
    import sys
    main=sys.modules.get("backend.app.main")
    if main:main.RATE.clear()
    providers.cloud_providers.CLIENT=None
    providers.cloud_providers.CATALOG.clear()
    providers.STATE.clear()
    providers.client = None
    yield
    providers.client = None


@pytest.fixture
def policy_doc():
    from pathlib import Path
    text = Path("datasets/samples/sample_company_policy.txt").read_text()
    return storage.ingest("sample_company_policy.txt", [(1, text)])


@pytest.fixture
def live_models(monkeypatch):
    """Configure fake live credentials; HTTP is intercepted by a mock transport in each test (never reaches Google)."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_LIGHT_MODEL", "gemini-3.1-flash-lite")
    monkeypatch.setenv("GEMINI_MEDIUM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_ADVANCED_MODEL", "gemini-3.6-flash")
    monkeypatch.setenv("GEMINI_VERIFIER_MODEL", "gemini-3.6-flash")
