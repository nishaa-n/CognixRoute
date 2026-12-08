"""Offline supervised routing training. Never calls providers or modifies a CognixRoute install."""
from pathlib import Path
import argparse,csv,json,hashlib,time,sys
import numpy as np
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV,StratifiedGroupKFold
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
import joblib
TARGETS=['intent_category','complexity_level','risk_level','expected_execution_pathway','preferred_model_or_tool','required_capabilities']

def load(root,name):
 with (root/(name+'_dataset.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def metrics(y,p):
 a,b,f,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
 labels=sorted(set(y)|set(p))
 return {'accuracy':accuracy_score(y,p),'macro_precision':a,'macro_recall':b,'macro_f1':f,'cases':len(y),'confusion_labels':labels,'confusion_matrix':confusion_matrix(y,p,labels=labels).tolist(),'class_report':classification_report(y,p,zero_division=0,output_dict=True)}
def model(c=1):return Pipeline([('features',FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),max_features=6000,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),max_features=6000,sublinear_tf=True))])),('clf',LogisticRegression(C=c,max_iter=1500,class_weight='balanced'))])
def probabilities(estimator,texts,temp):
 s=estimator.decision_function(texts)
 if s.ndim==1:s=np.column_stack((-s/2,s/2))
 s=s/temp;s=s-s.max(axis=1,keepdims=True);v=np.exp(s);return v/v.sum(axis=1,keepdims=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('.'));p.add_argument('--output',type=Path,default=Path('trained_offline'));p.add_argument('--allow-unreviewed',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--target',choices=TARGETS+['all'],default='all');args=p.parse_args()
 from validate_dataset import validate
 validate(args.data)
 data={s:load(args.data,s) for s in ['training','validation']+([] if args.smoke else ['testing'])}
 pending=sum(r['review_status'] not in ['approved','deterministically_validated'] for rows in data.values() for r in rows)
 if pending and not args.allow_unreviewed:raise SystemExit(f'{pending} labels require human review. Approve them in the CSVs first, or use --allow-unreviewed for explicitly provisional offline exploration; it never enables deployment.')
 if args.smoke:
  # Functional training check only; do not fit or score independent final-test examples (integrity audit reads schema/split metadata).
  data={s:[r for i,r in enumerate(rows) if i%12==0][:400] for s,rows in data.items()}
 args.output.mkdir(parents=True,exist_ok=True)
 report={'purpose':'smoke_training_check' if args.smoke else 'independent_final_test','production_modified':False,'provider_calls':0,'pending_review_labels':pending,'deployment_eligible':False,'dataset_counts':{s:len(v) for s,v in data.items()},'results':{},'split_policy':'Preassigned semantic task families and source chapters; never random row splitting. No final-test labels enter selection or calibration.'}
 for target in TARGETS if args.target=='all' else [args.target]:
  train,val=data['training'],data['validation'];x=[r['question'] for r in train];y=[r[target] or 'none' for r in train];vx=[r['question'] for r in val];vy=[r[target] or 'none' for r in val]
  start=time.perf_counter();classes=sorted(set(y));temp=1.;threshold=None
  if len(classes)==1:
   estimator=Pipeline([('features',TfidfVectorizer()),('clf',DummyClassifier(strategy='most_frequent'))]);estimator.fit(x,y);search_info={'method':'constant single-class fallback','reason':'Training split has one target class.'}
  else:
   estimator=model()
   if args.smoke:estimator.fit(x,y);search_info={'method':'smoke only; hyperparameter search skipped'}
   else:
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=70612026)
    search=GridSearchCV(estimator,{'clf__C':[.3,1.,3.]},cv=cv,scoring='f1_macro',n_jobs=1,error_score='raise')
    search.fit(x,y,groups=[r['leakage_group'] for r in train]);estimator=search.best_estimator_;search_info={'method':'3-fold stratified group cross-validation; training split only','selected_parameters':search.best_params_,'measured_cv_macro_f1':search.best_score_}
   classes=list(estimator.named_steps['clf'].classes_);known=[i for i,label in enumerate(vy) if label in classes]
   if known:
    # Scalar temperature selected on validation outcomes only. Unseen validation classes remain failures in reported metrics.
    positions=np.array([classes.index(vy[i]) for i in known]);scores={}
    for t in [.5,.75,1.,1.5,2.,3.]:
     probs=probabilities(estimator,[vx[i] for i in known],t);scores[t]=float(-np.log(np.maximum(probs[np.arange(len(known)),positions],1e-12)).mean())
    temp=min(scores,key=scores.get)
    probs=probabilities(estimator,vx,temp);pred=np.array(classes)[probs.argmax(axis=1)];confidence=probs.max(axis=1)
    candidates=[]
    for cutoff in np.linspace(.5,.99,50):
     accepted=confidence>=cutoff
     if accepted.sum()>=30 and np.mean(pred[accepted]==np.array(vy)[accepted])>=.95:candidates.append((accepted.sum(),float(cutoff)))
    if candidates:threshold=max(candidates)[1]
  validation=metrics(vy,estimator.predict(vx));result={'training_examples':len(train),'training_seconds':time.perf_counter()-start,'search':search_info,'validation':validation,'temperature':temp,'validation_escalation_threshold':threshold,'threshold_note':'No threshold means no measured validation cutoff met the requested selective precision at minimum support 30. This is classification confidence, not answer correctness.'}
  if not args.smoke:
   test=data['testing'];tx=[r['question'] for r in test];ty=[r[target] or 'none' for r in test];pred=estimator.predict(tx)
   result['independent_test']=metrics(ty,pred)
   result['unseen_test_labels']=sorted(set(ty)-set(classes))
   result['incorrect_predictions']=[{'id':r['unique_id'],'reference':a,'prediction':str(b)} for r,a,b in zip(test,ty,pred) if a!=b]
  else:result['independent_test']=None
  joblib.dump(estimator,args.output/(target+'.joblib'))
  if target=='intent_category' and len(classes)>2:
   word,char=[t for _,t in estimator.named_steps['features'].transformer_list];clf=estimator.named_steps['clf']
   artifact={'model_version':'cognixroute-supervised-offline-v1','dataset_version':'cognixroute-7500-v1','dataset_sha256':hashlib.sha256((args.data/'training_dataset.csv').read_bytes()).hexdigest(),'training_samples':len(train),'evaluation_samples':0 if args.smoke else len(data['testing']),'labels':classes,'word':{'vocab':word.vocabulary_,'idf':word.idf_.tolist()},'char':{'vocab':char.vocabulary_,'idf':char.idf_.tolist()},'coef':clf.coef_.tolist(),'intercept':clf.intercept_.tolist(),'temperature':temp,'heldout':result.get('independent_test'),'deployment_eligible':False,'algorithm':'TF-IDF word 1-2 + char_wb 3-4 and logistic regression; validation temperature scaling'}
   (args.output/'intent_model_candidate.json').write_text(json.dumps(artifact,default=lambda v:int(v) if isinstance(v,np.integer) else str(v)))
  report['results'][target]=result
  print(target,': offline model fitted; production unchanged',flush=True)
 (args.output/'measured_training_report.json').write_text(json.dumps(report,indent=2,default=float))
 print('Saved offline candidates and actual report to',args.output)
if __name__=='__main__':main()
