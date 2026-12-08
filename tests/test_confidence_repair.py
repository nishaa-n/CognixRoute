"""Confidence inference tests use explicit unit artifacts, never claimed as fitted results."""
import math
from types import SimpleNamespace
import pytest
from backend.app import answer_calibration as cal,storage
from backend.app.execution import Execution,NodeFailure
from backend.app.schemas import Request

def artifact(**kw):
    return dict(status='active',feature_names=cal.NAMES,coef=[0.0]*9,intercept=0.0,feature_min=[0.0]*9,feature_max=[1.0]*9,supported_intent_groups=['text'],gates={'unit_validation':True},**kw)

@pytest.mark.parametrize('threshold',[.7,.8,.9,.95,.99])
def test_identical_evidence_estimate_independent_of_target(threshold):
    model=artifact();model.update(isotonic_x=[0.,.4,.6,1.],isotonic_y=[.1,.95,.95,.95]);storage.set_config('answer_calibration:HYBRID_FREE',model)
    ex=Execution(Request(prompt='Example',threshold=threshold));ex.analysis={'score':.3,'intent':'explanation','group':'text','verification':'proportionate'}
    f={'verification_status':'heuristic','checks':[],'steps':[]};c=ex.assess(f,SimpleNamespace(expected_quality=.7))
    assert c['score']==.95 and c['threshold']==threshold and c['calibration']['plateau']
    assert c['meets_requirement']==(threshold<=.95) and not c['verified']


def test_distinct_evidence_changes_valid_prediction_without_forcing_variation():
    model=artifact();model['coef'][5]=-4;storage.set_config('answer_calibration:HYBRID_FREE',model)
    clean=cal.predict([0]*9,'HYBRID_FREE','text');failed=cal.predict([0]*5+[1,0,0,0],'HYBRID_FREE','text')
    assert failed<clean and clean==.5

@pytest.mark.parametrize('change',[{'coef':[0]*8},{'intercept':float('nan')},{'gates':{'validation':False},'deployment_eligible':True},{'feature_max':[1]*8},{'deployment_eligible':False},{'isotonic_x':[.5,.5],'isotonic_y':[.2,.9]}])
def test_invalid_or_ineligible_artifact_has_no_confidence(change):
    model=artifact();model.update(change);storage.set_config('answer_calibration:HYBRID_FREE',model)
    assert cal.predict([0]*9,'HYBRID_FREE','text') is None


def test_no_rounding_into_passing_threshold_and_no_text_media_fallback():
    p=.9499996;model=artifact();model['intercept']=math.log(p/(1-p));storage.set_config('answer_calibration:HYBRID_FREE',model)
    actual=cal.predict([0]*9,'HYBRID_FREE','text');assert actual<.95
    assert cal.predict([0]*9,'HYBRID_FREE','audio') is None
    assert cal.predict([0]*9,'HYBRID_FREE','vision') is None


def test_flags_cannot_fabricate_successful_verification():
    ex=Execution(Request(prompt='Example'));ex.analysis={'score':.3,'intent':'explanation','group':'text','verification':'proportionate'}
    for status in ('model_verified','evidence_supported','deterministically_verified','calibrated'):
        c=ex.assess({'verification_status':status,'checks':[],'steps':[]},SimpleNamespace(expected_quality=.7))
        assert not c['verified'] and not c['meets_requirement']


def test_target_99_does_not_stop_recovery_at_old_85_constant():
    ex=Execution(Request(prompt='Example',threshold=.99));ex.analysis={'group':'text','risk':'normal','verification':'proportionate'}
    ex.trace['confidence']={'score':.95,'calibrated':True,'status':'heuristic'}
    plan=SimpleNamespace(id='llm:light',nodes=[SimpleNamespace(component='light',operation='synthesize',model='model')])
    ex.trace['answer']=''
    assert ex.recovery(NodeFailure('low_confidence','Below target'),plan,{})


def test_incomplete_or_missing_input_never_claims_calibrated_answer():
    storage.set_config('answer_calibration:HYBRID_FREE',artifact())
    for analysis,status in [({'intent':'ambiguous'},'heuristic'),({'current_evidence_missing':True},'heuristic'),({},'incomplete')]:
        ex=Execution(Request(prompt='Example'));ex.analysis={'score':.3,'group':'text','verification':'proportionate',**analysis}
        c=ex.assess({'verification_status':status,'checks':[],'steps':[]},SimpleNamespace(expected_quality=.7))
        assert c['score'] is None and not c['calibrated'] and not c['meets_requirement']
