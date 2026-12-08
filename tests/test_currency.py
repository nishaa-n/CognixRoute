import time
from unittest.mock import AsyncMock
import httpx
import pytest
from backend.app import currency,storage

async def test_real_conversion_logic_and_cached_failure_fallback(monkeypatch):
    original=httpx.AsyncClient
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,json={'base':'USD','quote':'INR','rate':90.25,'date':'2026-12-04'})
    monkeypatch.setattr(currency.httpx,'AsyncClient',lambda **kw:original(transport=httpx.MockTransport(handler),**kw))
    fresh=await currency.refresh()
    assert fresh['rate']==90.25 and len(calls)==1
    await currency.refresh()
    assert len(calls)==1
    assert currency.to_usd(180.5,'INR',fresh)==2
    assert currency.to_usd(2,'USD',fresh)==2
    storage.set_config('usd_inr_reference',{**fresh,'fetched_at':time.time()-7*3600})
    storage.set_config('fx_last_attempt',0)
    def unavailable(request):return httpx.Response(503)
    monkeypatch.setattr(currency.httpx,'AsyncClient',lambda **kw:original(transport=httpx.MockTransport(unavailable),**kw))
    fallback=await currency.refresh()
    assert fallback['rate']==90.25 and fallback['status']=='stale'


def test_missing_rate_and_pinned_export():
    with pytest.raises(ValueError):currency.to_usd(10,'INR',{})
    source={'exchange_rate':{'rate':80,'date':'2026-01-01'},'rows':[{'cost':.01}],'summary':{'adaptive':{'estimated_cost_usd':.01},'fixed':{'estimated_cost_usd':.02}}}
    report=currency.report(source,'INR')
    assert report['rows'][0]['display_cost']==.8
    assert report['rows'][0]['cost']==.01
    assert report['summary']['fixed']['display_estimated_cost']==1.6
    assert source['rows'][0]=={'cost':.01}


def test_legacy_csv_exports_record_the_conversion_rate():
    from backend.app import benchmarks
    storage.set_config('usd_inr_reference',{'rate':90,'date':'2026-12-04','fetched_at':time.time()})
    legacy={'rows':[{'cost':.01,'case_id':'legacy','arm':'adaptive'}]}
    converted=currency.report(legacy,'INR')
    assert converted['exchange_rate']['rate']==90
    assert converted['conversion_rate_basis']=='current reference for legacy record'
    exported=benchmarks.to_csv(converted)
    assert 'usd_inr_rate' in exported and '2026-12-04' in exported
    assert ',90,' in exported


def test_zero_cost_needs_no_fabricated_exchange_rate():
    assert currency.to_usd(0,'INR',{})==0
    report=currency.report({'rows':[{'cost':0}]},'INR',{'rate':None,'status':'unavailable'})
    assert report['rows'][0]['display_cost']==0
    assert report['exchange_rate']['rate'] is None
