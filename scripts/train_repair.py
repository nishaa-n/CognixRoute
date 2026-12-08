"""Reproducible grouped model selection; frozen calibration and audit/final splits.
Run once per dataset version. All failures, not just a sample, are retained.
"""
import json,hashlib,time,sys,platform,math
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold,cross_validate
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,classification_report,log_loss
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scripts.train_intent import vectorizers
from backend.app import intent
DATA=Path('datasets/intent/intent_dataset_v2.jsonl')
OUT=Path('docs/results/repair');ART=Path('backend/app/artifacts/intent_model.json')
def metrics(y,p,labels):
 a,b,c,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
 return dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(a),macro_recall=float(b),macro_f1=float(c),correct_predictions=int(sum(a==b for a,b in zip(y,p))),incorrect_predictions=int(sum(a!=b for a,b in zip(y,p))),samples=len(y),per_class=classification_report(y,p,labels=labels,output_dict=True,zero_division=0),confusion_matrix={'labels':labels,'matrix':confusion_matrix(y,p,labels=labels).tolist()})
def ece(y,prob,labels):
 conf=prob.max(axis=1);ok=np.array([labels[i]==a for i,a in zip(prob.argmax(axis=1),y)]);bins=[]
 for l,h in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
  mask=(conf>l)&(conf<=h)
  if mask.any():bins.append(dict(low=float(l),high=float(h),samples=int(mask.sum()),confidence=float(conf[mask].mean()),accuracy=float(ok[mask].mean())))
 return dict(ece=sum(abs(b['confidence']-b['accuracy'])*b['samples']/len(y) for b in bins),bins=bins,brier=float(np.mean(np.sum((prob-np.array([[float(a==b) for b in labels] for a in y]))**2,axis=1))))
def context(r):
 k=r['intent'];mime='image/png' if k in ('image_understanding','chart_interpretation') else 'audio/wav' if k.startswith('audio') else 'text/csv' if k=='csv_analysis' else None
 return ([{'mime':mime,'name':'fixture'}] if mime else [], k.startswith('document'))
def errors(rows,p):
 out=[]
 for r,g in zip(rows,p):
  if r['intent']==g:continue
  if r['intent'].startswith('document') or g.startswith('document'):cause='Text wording overlaps document-specific tasks; explicit source context is required.'
  elif r['intent'] in intent.DETERMINISTIC:cause='Shared numeric vocabulary; operation-specific parser evidence is needed.'
  elif g.startswith('audio') or g in ('chart_interpretation','image_understanding','csv_analysis'):cause='Classifier alone lacks attachment context; production modality preconditions constrain the route.'
  else:cause='Sparse semantic coverage or ambiguous task boundaries in lexical features.'
  out.append(dict(text=r['text'],true=r['intent'],pred=g,root_cause=cause,family=r['family']))
 return out
def main():
 start=time.time();raw=DATA.read_bytes();rows=[json.loads(l) for l in raw.decode().splitlines()];splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','test','final')}
 train=splits['train'];x=[r['text'] for r in train];y=[r['intent'] for r in train];groups=[r['family'] for r in train]
 # No feature vocabulary is fitted outside each CV training fold.
 cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=731).split(x,y,groups));trials=[];best=None
 for algo,C,balanced in [('lr',1,None),('lr',4,None),('lr',16,None),('lr',4,'balanced'),('svm',1,None),('svm',4,'balanced')]:
  model=Pipeline([('features',FeatureUnion(vectorizers())),('model',LogisticRegression(C=C,max_iter=3000,class_weight=balanced) if algo=='lr' else LinearSVC(C=C,class_weight=balanced,max_iter=5000))])
  scores=cross_validate(model,x,y,cv=cv,scoring=['accuracy','f1_macro'],n_jobs=1)
  trial=dict(architecture=algo,C=C,class_weight=balanced,fold_accuracy=scores['test_accuracy'].tolist(),fold_macro_f1=scores['test_f1_macro'].tolist(),mean_macro_f1=float(scores['test_f1_macro'].mean()))
  trials.append(trial);print(json.dumps(trial),flush=True)
  if best is None or trial['mean_macro_f1']>best[0]:best=(trial['mean_macro_f1'],model,trial)
 model=best[1];model.fit(x,y);fu=model['features'];clf=model['model'];labels=list(clf.classes_)
 val=splits['validation'];vy=[r['intent'] for r in val];vs=model.decision_function([r['text'] for r in val])
 temperature=float(minimize_scalar(lambda t:log_loss(vy,softmax(vs/t,axis=1),labels=labels),bounds=(.2,5),method='bounded').x)
 word,char=fu.transformer_list[0][1],fu.transformer_list[1][1]
 old=json.loads(ART.read_text());artifact={**old,'model_version':'intent-groupcv-v2','dataset':str(DATA),'dataset_version':'intent_dataset_v2','dataset_sha256':hashlib.sha256(raw).hexdigest(),'training_date':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'algorithm':f"word/character TF-IDF + {best[2]['architecture']}, group-stratified CV, validation temperature scaling",'hyperparameters':best[2],'training_samples':len(train),'calibration_samples':len(val),'evaluation_samples':len(splits['final']),'temperature':temperature,'labels':labels,'feature_schema':{'blocks':['word','char'],'n_word':len(word.vocabulary_),'n_char':len(char.vocabulary_)},'word':{'vocab':{k:int(v) for k,v in word.vocabulary_.items()},'idf':word.idf_.tolist()},'char':{'vocab':{k:int(v) for k,v in char.vocabulary_.items()},'idf':char.idf_.tolist()},'coef':clf.coef_.tolist(),'intercept':clf.intercept_.tolist(),'synthetic_data':True}
 report={'what_was_trained':'Local request intent classifier only; Gemini weights unchanged','dataset_sha256':artifact['dataset_sha256'],'examples':{s:len(v) for s,v in splits.items()},'families':{s:len(set(r['family'] for r in v)) for s,v in splits.items()},'class_counts':dict(Counter(y)),'cv_trials':trials,'selected':best[2],'calibration':{'method':'temperature scaling on separate validation families','temperature':temperature,'before':ece(vy,softmax(vs,axis=1),labels),'after':ece(vy,softmax(vs/temperature,axis=1),labels)},'training_loss':float(log_loss(y,softmax(model.decision_function(x)/temperature,axis=1),labels=labels)),'validation_loss':float(log_loss(vy,softmax(vs/temperature,axis=1),labels=labels)),'hardware':platform.platform(),'caveat':'Curated synthetic training and author-written final requests, not a representative real-user trial. 87 final cases give wide uncertainty. Final set never used to select models, hyperparameters or calibration.'}
 # Compute old baseline before swapping artifact. Final is evaluated once for both frozen models.
 report['baseline']={}
 for split in ('test','final'):
  rr=splits[split];p=[intent.ml_predict(r['text'])['label'] for r in rr];report['baseline'][split]=metrics([r['intent'] for r in rr],p,labels)
 ART.write_text(json.dumps(artifact,separators=(',',':')));intent.reload_model()
 for split in ('test','final'):
  rr=splits[split];yy=[r['intent'] for r in rr];p=model.predict([r['text'] for r in rr]).tolist();pp=[intent.ml_predict(r['text'])['label'] for r in rr]
  assert p==pp,'Runtime export parity failed'
  m=metrics(yy,p,labels);m['errors']=errors(rr,p)
  hybrid=[intent.classify(r['text'],context(r)[0],context(r)[1],int(context(r)[1]))['intent'] for r in rr]
  m['hybrid']=metrics(yy,hybrid,sorted(set(labels+hybrid)));m['hybrid']['errors']=errors(rr,hybrid)
  report[split]=m
 report['training_duration_seconds']=time.time()-start;report['pure_python_parity_with_sklearn']=1.0
 held={k:report['final'][k] for k in ('accuracy','macro_precision','macro_recall','macro_f1')};artifact['heldout']=held
 ART.write_text(json.dumps(artifact,separators=(',',':')));intent.reload_model()
 report.update(heldout_test=held,per_class=report['final']['per_class'],confusion_matrix=report['final']['confusion_matrix'],misclassified_count=report['final']['incorrect_predictions'],misclassified_examples=report['final']['errors'])
 Path('docs/results/intent_training_report.json').write_text(json.dumps(report,indent=2));(OUT/'training_v2.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({'final':held,'legacy':{k:report['test'][k] for k in held},'duration':report['training_duration_seconds']},indent=2))
if __name__=='__main__':main()
