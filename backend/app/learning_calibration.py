"""Read-only calibration eligibility and observation accounting for the existing learning workflow."""
import hashlib,json,math
from collections import Counter,defaultdict
from . import storage,answer_calibration
REQUIRED={'train':50,'validation':15,'test':15}

def artifact_status(profile,group=None):
 key=f'answer_calibration:{group}:{profile}' if group in ('audio','vision') else 'answer_calibration:'+profile
 model=storage.config(key) or {}
 groups=model.get('supported_intent_groups',[])
 selected=group or next(iter(groups),None)
 low=model.get('feature_min',[]);high=model.get('feature_max',[])
 values=[(a+b)/2 for a,b in zip(low,high)] if len(low)==len(high)==len(answer_calibration.NAMES) else []
 try:check=answer_calibration.estimate(values,profile,selected)
 except (TypeError,ValueError,OverflowError):check={'status':'unavailable','reason':'Malformed calibration artifact'}
 eligible=check.get('status')=='eligible'
 return {**model,'artifact_status':model.get('status'),'status':'active' if eligible else 'unavailable','deployment_eligible':eligible,'reason':check.get('reason'),'artifact_key':key,'artifact_sha256':hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest() if model else None}

def readiness(mode,profile,rows):
 selected=[r for r in rows if r.get('provider_mode',profile)==profile]
 # Route collection is graded against fixed case references. Unknown grades never become negatives.
 groups=defaultdict(list)
 for r in selected:groups[r.get('intent_group','unknown')].append(r)
 groups['all']=selected
 result={}
 for group,items in groups.items():
  eligible=[];exclusions=Counter();seen=set();identities=defaultdict(set)
  for r in items:
   identity=r.get('case_id');text=' '.join(str(r.get('prompt','')).casefold().split())
   for identifier in (identity,text):
    if identifier:identities[identifier].add(r.get('split'))
  leaks={k for k,v in identities.items() if len(v)>1}
  for r in items:
   features=r.get('confidence_features');identity=r.get('case_id');split=r.get('split');text=' '.join(str(r.get('prompt','')).casefold().split())
   reason=None
   if mode!='live' or 'sandbox' in r.get('providers',[]) or 'sandbox-fixture' in r.get('models',[]):reason='sandbox'
   elif identity in leaks or text and text in leaks:reason='split_overlap'
   elif not identity or split not in REQUIRED:reason='missing_partition_identity'
   elif r.get('correct') not in (0,1,False,True):reason='ungraded'
   elif r.get('verification_status')=='deterministically_verified' or r.get('intent_group') in ('deterministic','vision','unknown',None):reason='incompatible_or_proof'
   elif not isinstance(features,list) or len(features)!=len(answer_calibration.NAMES) or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in features):reason='incompatible_features'
   signature=r.get('trace_id') or (identity,r.get('route_family'),split)
   if not reason and signature in seen:reason='duplicate_execution'
   if reason:exclusions[reason]+=1
   else:seen.add(signature);eligible.append(r)
  splits={s:{'samples':sum(r['split']==s for r in eligible),'correct':sum(r['split']==s and r['correct']==1 for r in eligible),'incorrect':sum(r['split']==s and r['correct']==0 for r in eligible),'required':n} for s,n in REQUIRED.items()}
  for v in splits.values():v.update(deficit=max(0,v['required']-v['samples']),missing_outcomes=[name for name in ('correct','incorrect') if not v[name]])
  result[group]={'total_observations':len(items),'eligible_observations':len(eligible),'correct':sum(r['correct']==1 for r in eligible),'incorrect':sum(r['correct']==0 for r in eligible),'splits':splits,'excluded':dict(exclusions),'split_overlap_identities':len(leaks),'minimum_scope':'Pooled artifact gates; per-group deficits are coverage diagnostics, not separately lowered thresholds'}
 artifact=artifact_status(profile) if mode=='live' else {'status':'unavailable','deployment_eligible':False,'reason':'Sandbox fixtures cannot establish Live answer calibration.'}
 all_rows=result['all'];parts=all_rows['splits'];ready=mode=='live' and all(not v['deficit'] and not v['missing_outcomes'] for v in parts.values())
 reason='; '.join(f"{s}: {v['samples']}/{v['required']} ({v['deficit']} missing), missing outcomes: {', '.join(v['missing_outcomes']) or 'none'}" for s,v in parts.items())
 return {'mode':mode,'provider_mode':profile,'groups':result,'artifact':artifact,'can_reuse':artifact['deployment_eligible'],'can_train':ready,'reason':artifact.get('reason')+'; '+reason,'required':REQUIRED}

def run(mode,profile,rows):
 audit=readiness(mode,profile,rows)
 if audit['can_reuse']:
  result={'status':'validated_existing','mode':mode,'provider_mode':profile,'deployment_eligible':True,'artifact_key':audit['artifact']['artifact_key'],'artifact_sha256':audit['artifact']['artifact_sha256'],'validation':audit['artifact'].get('validation'),'test':audit['artifact'].get('test'),'reason':'Reused compatible validated runtime artifact; no retraining or activation performed','readiness':audit}
 else:
  result={'status':'insufficient_data' if not audit['can_train'] else 'unavailable','mode':mode,'provider_mode':profile,'deployment_eligible':False,'reason':audit['reason']+('; Feature observations require independent provenance review before invoking the existing offline calibration trainer.' if audit['can_train'] else ''),'readiness':audit}
 # This is operation evidence, not a replacement runtime calibrator.
 storage.set_config('confidence_calibration:'+mode+':'+profile,result)
 return result
