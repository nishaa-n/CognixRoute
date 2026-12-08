"""Fit actual local observations with validation gates; preserve all failures and consumed audits."""
import json,time,math,hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from backend.app import storage,learning,providers,answer_calibration
from scripts.collect_hybrid import grade


def reliability(y,p):
 bins=[]
 for low in np.linspace(0,.9,10):
  selected=[(a,b) for a,b in zip(y,p) if low<=b<low+.1 or low==.9 and b==1]
  if selected:bins.append({'low':float(low),'samples':len(selected),'accuracy':float(np.mean([a for a,b in selected])),'confidence':float(np.mean([b for a,b in selected]))})
 return {'brier':float(brier_score_loss(y,p)),'ece':sum(b['samples']*abs(b['accuracy']-b['confidence']) for b in bins)/len(y),'reliability_bins':bins,'thresholds':[{ 'threshold':t,'coverage':float(np.mean(p>=t)),'accuracy':float(np.mean(y[p>=t])) if (p>=t).any() else None,'incorrect_high_confidence':int(((p>=t)&(y==0)).sum())} for t in (.5,.8,.9,.95,.99)]}


def main():
 storage.init();directory=storage.DATA/'router-training/live';path=directory/'collection_v3.json';collection=json.loads(path.read_text());changes=[]
 for row in collection['rows']:
  previous=row['correct'];row['correct']=int(grade(row.get('answer') or '',row['expected'],row['prompt'])) if row.get('answer') else 0
  row['independent_grade']='v2: explicit result/final numeric answer; input-number presence never suffices'
  if row['correct']!=previous:changes.append({'trace_id':row['trace_id'],'previous':previous,'regraded':row['correct']})
 collection['grading_revision']='v2';path.write_text(json.dumps(collection,indent=2))
 out=Path('docs/results/hybrid/learning');out.mkdir(parents=True,exist_ok=True);(out/'grading_corrections.json').write_text(json.dumps(changes,indent=2))
 policy=learning.fit('live');evaluation=learning.evaluate('live');activated=False
 try:learning.activate('live');activated=True
 except ValueError as error:policy['activation_limitation']=str(error)
 (out/'routing_policy.json').write_text(json.dumps({'candidate':policy,'evaluation':evaluation,'activated':activated},indent=2))
 rows=collection['rows'];splits={name:[r for r in rows if r['split']==name] for name in ('train','validation','test')}
 X={s:np.asarray([r['confidence_features'] for r in rr],dtype=float) for s,rr in splits.items()};y={s:np.asarray([r['correct'] for r in rr],dtype=int) for s,rr in splits.items()}
 report={'collection_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'samples':{s:len(r) for s,r in splits.items()},'provider_mode':'LOCAL_ONLY','domain':'supported generated numerical requests only','independent_groups':{s:len(set(r['case_id'] for r in rr)) for s,rr in splits.items()},'model_trials':[]}
 if len(set(y['train']))<2 or len(y['train'])<50 or len(y['validation'])<15:
  report['status']='insufficient_data'
 else:
  best=None
  for C in (.1,1,10):
   model=LogisticRegression(C=C,max_iter=2000).fit(X['train'],y['train']);pred=model.predict_proba(X['validation'])[:,1];error=brier_score_loss(y['validation'],pred)
   report['model_trials'].append({'C':C,'validation_brier':float(error)})
   if best is None or error<best[0]:best=(error,model)
  model=best[1];prior=float(y['train'].mean());prior_error=brier_score_loss(y['validation'],np.full(len(y['validation']),prior))
  validated=bool(best[0]<prior_error)
  artifact={'status':'active' if validated else 'rejected_not_better_than_base_rate','feature_names':answer_calibration.NAMES,'coef':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),'supported_intent_groups':['deterministic'],'feature_min':X['train'].min(axis=0).tolist(),'feature_max':X['train'].max(axis=0).tolist(),'dataset_sha256':report['collection_sha256'],'trained':time.time(),'limitations':'Only local numerical observations. No calibration claim for factual, document, vision/audio or Gemini answers.'}
  report.update(status=artifact['status'],validation=reliability(y['validation'],model.predict_proba(X['validation'])[:,1]),test=reliability(y['test'],model.predict_proba(X['test'])[:,1]),validation_base_rate_brier=float(prior_error),artifact=artifact)
  artifact.update(training_samples=len(y['train']),validation_samples=len(y['validation']),test_samples=len(y['test']),validation=report['validation'],test=report['test'])
  storage.set_config('answer_calibration:LOCAL_ONLY',artifact)
  (out/'answer_calibration_candidate.json').write_text(json.dumps(artifact,indent=2))
 (out/'confidence_training.json').write_text(json.dumps(report,indent=2));print(json.dumps({'policy_activated':activated,'policy_evaluation':evaluation,'calibration':report}),flush=True)
if __name__=='__main__':main()
