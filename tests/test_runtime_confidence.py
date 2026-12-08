"""Focused loader tests; fixtures are unit data, not calibration measurements."""
import json
from backend.app import answer_calibration as cal,storage
from tests.test_confidence_repair import artifact

def test_missing_runtime_record_reuses_only_eligible_packaged_artifact(tmp_path,monkeypatch):
 monkeypatch.setenv('NEUROROUTE_DISABLE_BOOTSTRAP','0');monkeypatch.setattr(cal,'ARTIFACT_DIR',tmp_path)
 (tmp_path/'answer_calibration_hybrid_free.json').write_text(json.dumps(artifact()))
 r=cal.estimate([0]*9,'HYBRID_FREE','text')
 assert r['probability']==.5 and r['artifact_source']=='validated packaged artifact'
 storage.set_config('answer_calibration:HYBRID_FREE',{'status':'inactive'})
 assert cal.estimate([0]*9,'HYBRID_FREE','text')['probability'] is None
 assert cal.estimate([0]*9,'GEMINI_ONLY','text')['probability'] is None

def test_bounds_explain_real_exclusion_without_clamping():
 model=artifact();model['feature_max'][0]=.8;storage.set_config('answer_calibration:HYBRID_FREE',model)
 r=cal.estimate([.9]+[0]*8,'HYBRID_FREE','text')
 assert r['probability'] is None and 'complexity=0.9 outside [0, 0.8]' in r['reason']
