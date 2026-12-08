"""Train on genuinely measured, pre-split route executions; never synthetic timing.
Candidate estimators remain inactive unless validation improves the constant prior.
"""
import json,time,sys,hashlib
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import mean_absolute_error,brier_score_loss

def features(r):return {'complexity':r['complexity'],'group='+r['intent_group']:1,'route='+r['route_family']:1}
def main(path):
 raw=Path(path).read_bytes();col=json.loads(raw);assert col['mode']=='live'
 rows=col['rows'];splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','test')}
 fam={s:set(r['case_id'] for r in rr) for s,rr in splits.items()};assert not(fam['train']&fam['validation'] or fam['train']&fam['test'] or fam['validation']&fam['test'])
 v=DictVectorizer(sparse=False);X={};X['train']=v.fit_transform([features(r) for r in splits['train']]);X.update({s:v.transform([features(r) for r in splits[s]]) for s in ('validation','test')})
 report={'source_sha256':hashlib.sha256(raw).hexdigest(),'source':'real live route collection; no new execution or simulated telemetry','samples':{s:len(rr) for s,rr in splits.items()},'created':time.time(),'components':{}};artifact={'version':1,'feature_names':v.get_feature_names_out().tolist(),'models':{}}
 for target in ('latency_ms','tokens'):
  y={s:np.array([r[target] for r in rr],float) for s,rr in splits.items()};trials=[]
  for alpha in (1,10,100):
   m=Ridge(alpha=alpha).fit(X['train'],np.log1p(y['train']));mae=mean_absolute_error(y['validation'],np.expm1(m.predict(X['validation'])).clip(0));trials.append((mae,alpha,m))
  err,alpha,m=min(trials,key=lambda t:t[0]);base=float(np.median(y['train']));be=float(mean_absolute_error(y['validation'],np.full(len(y['validation']),base)));pred=np.expm1(m.predict(X['test'])).clip(0)
  report['components'][target]={'algorithm':'Ridge regression on log(1+outcome)','alpha':alpha,'validation_mae':float(err),'constant_prior_validation_mae':be,'test_mae':float(mean_absolute_error(y['test'],pred)),'test_samples':len(pred),'active':bool(err<be),'limitations':'Small historical dataset; provider/model availability and hardware drift. No inference-time success guarantee.'}
  artifact['models'][target]={'coef':m.coef_.tolist(),'intercept':float(m.intercept_),'active':bool(err<be),'transform':'expm1'}
 y={s:np.array([r['correct'] for r in rr]) for s,rr in splits.items()}
 if len(set(y['train']))==2:
  m=LogisticRegression(C=1,max_iter=2000).fit(X['train'],y['train']);p=m.predict_proba(X['validation'])[:,1];base=float(y['train'].mean());err=float(brier_score_loss(y['validation'],p));be=float(brier_score_loss(y['validation'],np.full(len(p),base)))
  report['components']['route_success']={'algorithm':'L2 logistic regression','validation_brier':err,'prior_validation_brier':be,'test_brier':float(brier_score_loss(y['test'],m.predict_proba(X['test'])[:,1])),'active':bool(err<be),'limitations':'Correctness rubric is a proxy, not a separately labelled provider-failure or calibrated final-answer model.'}
  artifact['models']['route_success']={'coef':m.coef_[0].tolist(),'intercept':float(m.intercept_[0]),'active':bool(err<be),'transform':'sigmoid'}
 artifact['provider_mode']=col.get('provider_mode','HYBRID_FREE')
 target=Path('backend/app/artifacts/performance_models_local.json') if artifact['provider_mode']=='LOCAL_ONLY' else Path('backend/app/artifacts/performance_models.json')
 report_path=Path('docs/results/hybrid/performance_training.json') if artifact['provider_mode']=='LOCAL_ONLY' else Path('docs/results/repair/performance_training.json')
 target.write_text(json.dumps(artifact));report_path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1])
