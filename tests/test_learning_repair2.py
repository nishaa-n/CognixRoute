"""Repair 2 tests use declared unit records, never real training observations."""
import pytest
from backend.app import learning,learning_monitor as monitor,learning_calibration as calibration,storage

def unit_row(split='train',**kw):
 return {'case_id':'unit-'+split,'split':split,'correct':1,'confidence_features':[.3,0,0,0,0,0,0,0,.8],'intent_group':'text','provider_mode':'HYBRID_FREE',**kw}

def test_exact_deficits_and_sandbox_separation():
 r=calibration.readiness('live','HYBRID_FREE',[unit_row()])
 assert r['groups']['all']['splits']['train']['deficit']==49
 assert r['groups']['all']['splits']['validation']['deficit']==15
 assert r['groups']['all']['splits']['test']['deficit']==15
 assert not r['can_reuse'] and not r['can_train']
 r=calibration.readiness('sandbox','HYBRID_FREE',[unit_row()])
 assert r['groups']['all']['eligible_observations']==0 and not r['can_train']

def test_ungraded_overlap_and_duplicate_not_calibration_evidence():
 rows=[unit_row(),unit_row(),unit_row('validation',case_id='unit-train'),unit_row('test',correct=None)]
 r=calibration.readiness('live','HYBRID_FREE',rows)['groups']['all']
 assert r['eligible_observations']==0 and r['excluded']['ungraded']==1 and r['excluded']['split_overlap']==3

def test_step5_does_not_activate_unused_legacy_scalar_model():
 old={'status':'active','a':2,'b':1};storage.set_config('confidence_calibration:live',old)
 result=learning.calibrate('live',[unit_row()],provider_mode='GEMINI_ONLY')
 assert result['status']=='insufficient_data' and not result['deployment_eligible']
 assert storage.config('confidence_calibration:live')==old
 assert storage.config('answer_calibration:GEMINI_ONLY') is None

def test_stale_completion_rejected_and_failed_gates_not_completed():
 monitor.finish('live','HYBRID_FREE','evaluate',{'policy_not_worse':False})
 row=monitor.controls({'candidate':{'provider_mode':'HYBRID_FREE','heldout':{'policy_not_worse':False}}},'live','HYBRID_FREE')['evaluate']
 assert row['status']=='Blocked'
 monitor.write('live','HYBRID_FREE','calibrate',status='Completed')
 assert monitor.controls({},'live','HYBRID_FREE')['calibrate']['status']=='Blocked'


def test_collection_leakage_modes_profiles_and_force_activation():
 with pytest.raises(ValueError,match='overlap'):learning.validate_collection({'mode':'live','rows':[unit_row(),unit_row('test',case_id='unit-train')]},'live')
 with pytest.raises(ValueError,match='Sandbox'):learning.validate_collection({'mode':'live','rows':[unit_row(providers=['sandbox'])]},'live')
 with pytest.raises(ValueError,match='provider'):learning.validate_collection({'mode':'live','provider_mode':'LOCAL_ONLY'},'live','HYBRID_FREE')
 storage.set_config('router_policy_candidate_v3:live',{'mode':'live','validated':False})
 with pytest.raises(ValueError,match='cannot be bypassed'):learning.activate('live',force=True)


@pytest.mark.asyncio
async def test_completed_checkpoint_reused_without_provider_execution(monkeypatch):
    import json,hashlib
    cases,version=learning.load_cases();path=storage.workspace_data()/'router-training'/'live'/'collection_v3.json';path.parent.mkdir(parents=True,exist_ok=True)
    saved={'mode':'live','provider_mode':'HYBRID_FREE','case_signature':hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),'rows':[unit_row()],'partial':False,'dataset_version':version}
    path.write_text(json.dumps(saved))
    def forbidden(*args,**kwargs):raise AssertionError('Completed observations must not consume provider quota')
    monkeypatch.setattr(learning,'Execution',forbidden)
    result=await learning.collect('live')
    assert result['reused_checkpoint'] and result['rows']==saved['rows']


def test_new_candidate_does_not_inherit_previous_activation_completion():
    monitor.write('live','HYBRID_FREE','activate',status='Completed')
    state={'candidate':{'trained':'new','provider_mode':'HYBRID_FREE','validated':True,'heldout':{'policy_not_worse':True}},'active':{'trained':'old','provider_mode':'HYBRID_FREE','validated':True,'heldout':{'policy_not_worse':True}}}
    assert monitor.controls(state,'live','HYBRID_FREE')['activate']['status']=='Blocked'


def test_monitor_payload_hides_other_profile_policy(monkeypatch):
    monkeypatch.setattr(learning,'status',lambda mode,profile:{'candidate':{'provider_mode':'HYBRID_FREE','heldout':{'policy_not_worse':True}},'active':{'provider_mode':'HYBRID_FREE'}})
    snapshot=monitor.snapshot('live','GEMINI_ONLY')
    assert snapshot['routing']['candidate'] is None and snapshot['routing']['active'] is None
