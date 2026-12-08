"""Pure-Python inference for validated models trained on real route telemetry.
Predictions are estimates, never actual execution metrics or billing.
"""
import json,math
from functools import lru_cache
from pathlib import Path
PATH=Path(__file__).parent/'artifacts/performance_models.json'
@lru_cache(maxsize=2)
def load(stamp,path=None):return json.loads(Path(path or PATH).read_text())
def predict(analysis,family,mode):
 from . import providers
 path=PATH.parent/'performance_models_local.json' if providers.PROVIDER_MODE.get()=='LOCAL_ONLY' else PATH
 if mode!='live' or not path.exists():return {}
 a=load(path.stat().st_mtime_ns,str(path))
 if a.get('provider_mode')=='LOCAL_ONLY' and family!='local':return {} # Model mappings changed after collection; only provider-independent tool estimates transfer.
 features={'complexity':analysis['score'],'group='+analysis['group']:1,'route='+family:1}
 if 'route='+family not in a['feature_names']:return {}
 x=[features.get(k,0) for k in a['feature_names']];out={}
 for name,m in a['models'].items():
  if not m.get('active'):continue
  s=m['intercept']+sum(w*v for w,v in zip(m['coef'],x));out[name]=max(0,math.expm1(min(25,s))) if m['transform']=='expm1' else 1/(1+math.exp(-max(-50,min(50,s))))
 return {'estimated_from':'validated historical live execution models','predictions':out,'note':'Small historical sample; these are predictions, not measured request outcomes.'}
