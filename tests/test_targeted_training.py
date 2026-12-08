"""Candidate isolation and real exported-artifact compatibility; no provider calls."""
import hashlib
import json
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app import intent, answer_calibration as cal, storage
from backend.app.main import app
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'docs/results/targeted_training_20261208'
ART=ROOT/'backend/app/artifacts/targeted_training_20261208'

def read(path):
    return json.loads(path.read_text())


def test_current_model_endpoint_separates_champion_and_candidate():
    response=TestClient(app).get('/api/intent-model')
    assert response.status_code==200
    info=response.json(); measured=read(RESULTS/'candidate_status.json')
    assert info['model_version']==measured['baseline_model_version']
    assert info['heldout']['accuracy']==measured['classification']['before']['accuracy']
    assert info['targeted_training']['classification']['candidate']==measured['classification']['candidate']
    assert not info['targeted_training']['production_promoted']
    assert not info['targeted_training']['classification']['deployment_eligible']
    assert not info['targeted_training']['calibration']['deployment_eligible']


def test_candidate_metadata_is_not_attached_to_another_champion():
    assert intent._targeted_training_status({'model_version':'different','dataset_sha256':'different'}) is None


def test_exported_classifier_does_not_replace_runtime_model():
    before=intent.reload_model(); candidate=read(ART/'intent_candidate.json')
    rows=[json.loads(line) for line in (ROOT/'datasets/intent/intent_dataset_v2.jsonl').read_text().splitlines()]
    for row in [r for r in rows if r['split']=='validation'][::25]:
        result=intent._predict_model(row['text'],candidate)
        assert result['label'] in candidate['labels']
    assert intent.model_info()['model_version']==before['model_version']
    assert candidate['status']=='candidate' and not candidate['production_active']


def test_calibration_cannot_activate_or_extrapolate_complex_evidence():
    candidate=read(ART/'answer_calibration_candidate.json')
    storage.set_config('answer_calibration:HYBRID_FREE',candidate)
    row=read(RESULTS/'calibration_observation_manifest.json')['splits']['test'][0]
    assert cal.estimate(row['confidence_features'],'HYBRID_FREE',row['intent_group'])['probability'] is None
    # Unit-only gate bypass demonstrates that the fitted feature bounds still protect runtime.
    candidate.update(status='active',deployment_eligible=True,gates={'unit_only':True})
    storage.set_config('answer_calibration:HYBRID_FREE',candidate)
    f=list(row['confidence_features']);f[0]=.907
    result=cal.estimate(f,'HYBRID_FREE','reasoning')
    assert result['probability'] is None and 'outside' in result['reason']


def test_all_fitted_calibration_questions_remain_disjoint():
    splits=read(RESULTS/'calibration_observation_manifest.json')['splits']
    norm=lambda x:' '.join(x.casefold().split())
    keys={s:{norm(r['prompt']) for r in rows} for s,rows in splits.items()}
    assert not keys['train'] & (keys['validation']|keys['test'])
    assert not keys['validation'] & keys['test']
    report=read(RESULTS/'calibration_report.json')
    assert report['samples']=={s:len(rows) for s,rows in splits.items()}
    assert not report['gates']['ece_not_worse_than_champion']
    assert not report['gates']['completed_answer_ece_below_0_05']
