import time
from unittest.mock import AsyncMock
import pytest
from backend.app import component_health as h,providers as p,storage,routing

@pytest.mark.asyncio
async def test_cloud_recovery_does_not_require_gemini_credentials(monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    monkeypatch.setattr(h,'resolve',lambda tier:{'available':bool(h.saved(tier,'groq:configured').get('ok'))})
    monkeypatch.setattr(p,'TIERS',['advanced'])
    monkeypatch.setattr(p,'fallback_models',lambda tier:['groq:configured'])
    monkeypatch.setattr(p,'availability',lambda model:(True,'eligible'))
    monkeypatch.setattr(p.cloud_providers,'discover',AsyncMock())
    gemini=AsyncMock();monkeypatch.setattr(p,'discover_models',gemini)
    async def generate(model,*args,**kwargs):
        p.record_success(model,10)
        return {'text':'{"full_packets":39,"leftover_pens":0}','usage':{'totalTokenCount':10},'cost':None,'attempts':1}
    monkeypatch.setattr(p,'generate',generate)
    result=await h.discover_operational()
    assert result['ok'] and result['checked'][0]['model']=='groq:configured'
    assert storage.config('operational_models')['advanced']==['groq:configured']
    assert not gemini.called

@pytest.mark.asyncio
async def test_probe_budget_still_blocks_background_recovery(monkeypatch):
    monkeypatch.setattr(h,'resolve',lambda tier:{'available':False})
    storage.set_config('health_probe_log',[time.time()]*32)
    generate=AsyncMock();monkeypatch.setattr(p,'generate',generate)
    result=await h.discover_operational()
    assert result['reason']=='Probe budget reserved for inference'
    assert not generate.called
