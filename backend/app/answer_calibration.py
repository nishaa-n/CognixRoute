"""Final-answer calibration. No probability is returned without a validated fitted artifact."""
import bisect
import math
import os,json,hashlib
from pathlib import Path
ARTIFACT_DIR=Path(__file__).parent/"artifacts"
from . import storage
NAMES=['complexity','deterministic','source','independent_model','model_check','failure','missing_evidence','ambiguous','route_quality']

def features(analysis,status,independent=False,failed=False,quality=0):
    return [float(analysis.get('score',0)),float(status=='deterministically_verified'),float(status=='evidence_supported'),float(independent and status=='model_verified'),float(status=='model_verified'),float(failed),float(bool(analysis.get('current_evidence_missing'))),float(analysis.get('intent')=='ambiguous'),float(quality)]


def _interp_isotonic(p, xs, ys):
    """Evaluate bounded monotonic piecewise-linear isotonic map at p."""
    if not xs or len(xs) != len(ys):
        return p
    if p <= xs[0]:
        return float(ys[0])
    if p >= xs[-1]:
        return float(ys[-1])
    i = bisect.bisect_right(xs, p)
    x0, x1 = xs[i - 1], xs[i]
    y0, y1 = ys[i - 1], ys[i]
    if x1 <= x0:
        return float(y0)
    return float(y0 + (y1 - y0) * ((p - x0) / (x1 - x0)))


def estimate(values, provider_mode, intent_group=None):
    """Threshold-independent inference from a compatible, deployment-eligible artifact."""
    key = f'answer_calibration:{intent_group}:{provider_mode}' if intent_group in ('vision','audio') else 'answer_calibration:'+provider_mode
    model = storage.config(key)
    source='runtime configuration'
    # A missing configuration record must not strand an otherwise deployable portable artifact.
    # Explicit inactive/rejected records and disabled bootstrap are never overridden.
    if model is None and provider_mode in ('HYBRID_FREE','LOCAL_ONLY','GEMINI_ONLY') and intent_group!='vision' and os.getenv('NEUROROUTE_DISABLE_BOOTSTRAP')!='1':
        suffix=provider_mode.lower().replace('_only','')
        path=ARTIFACT_DIR/f"answer_calibration_{intent_group+'_' if intent_group=='audio' else ''}{suffix}.json"
        try:model=json.loads(path.read_text());source='validated packaged artifact'
        except (OSError,ValueError):model=None
    unavailable = lambda reason: {'probability':None,'status':'unavailable','reason':reason,'artifact_key':key,'plateau':False}
    if intent_group == 'vision':return unavailable('Image inference has been removed; text calibration is not applicable')
    if not isinstance(model,dict) or model.get('status')!='active':return unavailable('No active calibration artifact for this provider/domain')
    if model.get('deployment_eligible') is False:return unavailable('Artifact is explicitly deployment-ineligible')
    gates=model.get('gates')
    # Active is an operational flag, not evidence that held-out validation passed.
    if isinstance(gates,dict) and gates and any(v is not True for v in gates.values()):return unavailable('Artifact deployment validation gates failed')
    if not isinstance(gates,dict) or not gates:
        if model.get('deployment_eligible') is not True:return unavailable('Artifact has no passing deployment eligibility evidence')
        for name in ('validation_metrics','test_metrics'):
            metrics=model.get(name) or {}
            ece=metrics.get('ece',metrics.get('ece_10_bins'))
            if not isinstance(ece,(int,float)) or not math.isfinite(ece) or not 0<=ece<.05:return unavailable('Artifact held-out calibration validation is unavailable or failed')
    if model.get('provider_mode',provider_mode)!=provider_mode:return unavailable('Artifact provider profile mismatch')
    if model.get('feature_names')!=NAMES:return unavailable('Runtime feature schema mismatch')
    if intent_group not in model.get('supported_intent_groups',[]):return unavailable('Execution intent is outside the validated calibration domain')
    def vector(v):return isinstance(v,(list,tuple)) and len(v)==len(NAMES) and all(isinstance(x,(int,float)) and math.isfinite(x) for x in v)
    coef=model.get('coef');low=model.get('feature_min');high=model.get('feature_max');intercept=model.get('intercept')
    if not all(vector(v) for v in (values,coef,low,high)) or not isinstance(intercept,(int,float)) or not math.isfinite(intercept):return unavailable('Incomplete or non-finite calibration coefficients/features/bounds')
    if any(a>b for a,b in zip(low,high)):return unavailable('Invalid calibration feature bounds')
    outside=[f'{name}={v:g} outside [{a:g}, {b:g}]' for name,v,a,b in zip(NAMES,values,low,high) if v<a-1e-9 or v>b+1e-9]
    if outside:return unavailable('Execution evidence is outside the artifact validation bounds: '+ '; '.join(outside))
    z=sum(a*b for a,b in zip(coef,values))+intercept
    if not math.isfinite(z):return unavailable('Non-finite calibration prediction')
    p=1/(1+math.exp(-max(-40,min(40,z))))
    xs=model.get('isotonic_x');ys=model.get('isotonic_y');plateau=False
    if xs is not None or ys is not None:
        if not isinstance(xs,list) or not isinstance(ys,list) or len(xs)!=len(ys) or len(xs)<2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xs+ys):return unavailable('Invalid isotonic calibration map')
        if any(a>=b for a,b in zip(xs,xs[1:])) or any(a>b for a,b in zip(ys,ys[1:])) or any(not 0<=v<=1 for v in xs+ys):return unavailable('Isotonic map is not bounded and monotonic')
        i=max(1,min(len(xs)-1,bisect.bisect_right(xs,p)))
        plateau=ys[i-1]==ys[i] or p<=xs[0] or p>=xs[-1]
        p=_interp_isotonic(p,xs,ys)
    # Do not round before the execution threshold comparison.
    return {'probability':max(0.,min(1.,p)),'status':'eligible','reason':'Fitted isotonic probability plateau; shared estimates are expected' if plateau else 'Compatible artifact with passing validation gates','artifact_key':key,'artifact_source':source,'artifact_sha256':hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest(),'method':model.get('selected_method',model.get('method','logistic calibration')),'plateau':plateau}


def predict(values,provider_mode,intent_group=None):
    return estimate(values,provider_mode,intent_group)['probability']
