import asyncio
import json
import pytest
from backend.app import learning_monitor as monitor


def state(**overrides):
    return dict(can_train=False, can_calibrate=False, candidate=None, active=None, collection={}, **overrides)


def test_persisted_progress_failures_and_restart():
    monitor.start('sandbox','LOCAL_ONLY','collect')
    monitor.progress('sandbox','LOCAL_ONLY','collect',2,5)
    row=monitor.controls(state(),'sandbox','LOCAL_ONLY')['collect']
    assert row['status']=='Running' and row['progress_percent']==40
    monitor.fail('sandbox','LOCAL_ONLY','collect','actual execution failure')
    assert monitor.controls(state(),'sandbox','LOCAL_ONLY')['collect']['reason']=='actual execution failure'
    monitor.fail('sandbox','LOCAL_ONLY','fit','insufficient independent outcomes',True)
    assert monitor.controls(state(),'sandbox','LOCAL_ONLY')['fit']['reason']=='insufficient independent outcomes'
    monitor.write('sandbox','LOCAL_ONLY','collect',status='Running',boot='old-process')
    # write always attaches this boot; simulate a persisted row from a previous process.
    from backend.app import storage
    row=storage.config(monitor.key('sandbox','LOCAL_ONLY','collect'))
    row['boot']='old-process'
    storage.set_config(monitor.key('sandbox','LOCAL_ONLY','collect'),row)
    assert monitor.controls(state(),'sandbox','LOCAL_ONLY')['collect']['status']=='Blocked'


def test_profile_isolation_and_activation_gate():
    monitor.start('live','LOCAL_ONLY','fit')
    assert monitor.controls(state(),'live','HYBRID_FREE')['fit']['status']=='Blocked'
    assert monitor.controls(state(),'sandbox','LOCAL_ONLY')['fit']['status']=='Blocked'
    assert not monitor.controls(state(),'live','LOCAL_ONLY')['activate']['enabled']
    with pytest.raises(ValueError):
        with monitor.track('sandbox','LOCAL_ONLY','activate'):
            raise ValueError('Policy has not passed validation')
    assert monitor.controls(state(),'sandbox','LOCAL_ONLY')['activate']['reason']=='Policy has not passed validation'


def test_read_only_snapshot_sandbox_and_stream(monkeypatch):
    from backend.app import learning,intent
    monkeypatch.setattr(learning,'status',lambda mode,profile='HYBRID_FREE':dict(state(),provider_calibration={'LOCAL_ONLY':{'status':'active'}}))
    monkeypatch.setattr(intent,'model_info',lambda:{'loaded':True,'heldout':{'accuracy':.8}})
    def forbidden(*args,**kwargs):raise AssertionError('Monitoring must not execute learning')
    for name in ('fit','evaluate','activate','calibrate','collect'):monkeypatch.setattr(learning,name,forbidden)
    snap=monitor.snapshot('sandbox','LOCAL_ONLY')
    assert snap['selected_calibration'] is None and snap['routing']['provider_calibration']=={}
    assert monitor.snapshot('live','LOCAL_ONLY')['selected_calibration']['status']=='active'
    async def first():
        stream=monitor.events('sandbox','LOCAL_ONLY')
        event=await anext(stream)
        await stream.aclose()
        return event
    event=asyncio.run(first())
    assert event.startswith('event: snapshot\n')
    assert json.loads(event.split('data: ')[1])['model']['heldout']['accuracy']==.8

@pytest.mark.asyncio
async def test_actual_sandbox_learning_workflow():
    from backend.app import learning,storage
    from backend.app.main import learning_fit,learning_evaluate,learning_activate,learning_calibrate
    monitor.start('sandbox','HYBRID_FREE','collect')
    result=await learning.collect('sandbox',on_progress=lambda d,t:monitor.progress('sandbox','HYBRID_FREE','collect',d,t))
    monitor.finish('sandbox','HYBRID_FREE','collect',result)
    assert monitor.snapshot('sandbox','HYBRID_FREE')['steps']['collect']['status']=='Completed'
    candidate=learning_fit('sandbox','HYBRID_FREE')
    assert candidate['training_samples']>=10
    evaluation=learning_evaluate('sandbox','HYBRID_FREE')
    assert evaluation['cases']>0
    snap=monitor.snapshot('sandbox','HYBRID_FREE')
    assert snap['steps']['fit']['status']=='Completed'
    assert snap['steps']['evaluate']['status']=='Completed'
    if candidate.get('validated') and evaluation.get('policy_not_worse'):
        learning_activate('sandbox','HYBRID_FREE')
        assert monitor.snapshot('sandbox','HYBRID_FREE')['steps']['activate']['status']=='Completed'
    else:
        from fastapi import HTTPException
        with pytest.raises(HTTPException):learning_activate('sandbox','HYBRID_FREE')
        assert monitor.snapshot('sandbox','HYBRID_FREE')['steps']['activate']['status']=='Blocked'
    calibration=learning_calibrate('sandbox','HYBRID_FREE')
    expected='Blocked' if calibration.get('status')=='insufficient_data' else 'Completed'
    assert monitor.snapshot('sandbox','HYBRID_FREE')['steps']['calibrate']['status']==expected
    assert storage.config('router_policy_v3:live') is None


def test_account_isolation():
    from backend.app.auth.context import set_current_owner,reset_current_owner
    token=set_current_owner('monitor-user-one')
    try:monitor.start('sandbox','LOCAL_ONLY','collect')
    finally:reset_current_owner(token)
    token=set_current_owner('monitor-user-two')
    try:assert monitor.controls(state(),'sandbox','LOCAL_ONLY')['collect']['status']=='Pending'
    finally:reset_current_owner(token)
