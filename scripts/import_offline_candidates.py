from pathlib import Path
import csv,json,hashlib,joblib,numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
import argparse,tempfile,zipfile
parser=argparse.ArgumentParser(description='Import only trusted self-generated sklearn candidate archives; joblib is decoded offline, never in the server.')
parser.add_argument('--archive',type=Path,required=True);parser.add_argument('--dataset',type=Path,required=True)
args=parser.parse_args();root=Path(__file__).resolve().parents[1];dataset=args.dataset;src=Path(tempfile.mkdtemp(prefix='cognix-colab-import-'));out=root/'backend/app/artifacts/experimental_colab';out.mkdir(exist_ok=True)
with zipfile.ZipFile(args.archive) as archive:
 assert sum(i.file_size for i in archive.infolist())<150_000_000,'Archive too large'
 for i in archive.infolist():
  assert (src/i.filename).resolve().is_relative_to(src.resolve()),'Unsafe archive path'
  assert (i.external_attr>>16)&0o170000!=0o120000,'Archive symlinks are not allowed'
 archive.extractall(src)
provided=json.loads((src/'intent_model_candidate.json').read_text())
assert provided.get('dataset_sha256')==hashlib.sha256((dataset/'training_dataset.csv').read_bytes()).hexdigest(),'Candidate training-data fingerprint mismatch'
report=json.loads((src/'measured_training_report.json').read_text());rows={s:list(csv.DictReader((dataset/(s+'_dataset.csv')).open())) for s in ['training','validation','testing']};models={};audit={}
def probs(model,x,t):
 z=model.decision_function(x)
 if z.ndim==1:z=np.column_stack([-z/2,z/2])
 z=z/t;z-=z.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
def calibration(y,p,classes):
 classes=list(classes);pred=np.array(classes)[p.argmax(axis=1)];conf=p.max(axis=1);correct=pred==np.array(y);pos={v:i for i,v in enumerate(classes)}
 gold=np.zeros_like(p);unknown=np.array([v not in pos for v in y])
 for i,v in enumerate(y):
  if v in pos:gold[i,pos[v]]=1
 brier=np.mean(np.sum((p-gold)**2,axis=1)+unknown)
 assigned=np.array([p[i,pos[v]] if v in pos else 0 for i,v in enumerate(y)])
 bins=[]
 for i in range(10):
  mask=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1))
  if mask.any():bins.append({'count':int(mask.sum()),'mean_confidence':float(conf[mask].mean()),'accuracy':float(correct[mask].mean())})
 return {'ece_10_equal_width_bins':sum(b['count']*abs(b['mean_confidence']-b['accuracy']) for b in bins)/len(y),'multiclass_brier_sum':float(brier),'negative_log_likelihood_capped_1e_12':float(-np.log(np.maximum(assigned,1e-12)).mean()),'unseen_label_cases':int(unknown.sum()),'reliability_bins':bins}
for target,scores in report['results'].items():
 model=joblib.load(src/(target+'.joblib'));assert type(model).__module__.startswith('sklearn.')
 features=model.named_steps['features'];clf=model.named_steps['clf'];assert type(clf).__name__=='LogisticRegression'
 word,char=[v for _,v in features.transformer_list];coef=clf.coef_.copy();inter=clf.intercept_.copy();assert np.isfinite(coef).all() and np.isfinite(inter).all();labels=list(map(str,clf.classes_))
 if len(labels)==2:coef=np.vstack([-coef[0]/2,coef[0]/2]);inter=np.array([-inter[0]/2,inter[0]/2])
 m={'labels':labels,'word':{'vocab':{k:int(v) for k,v in word.vocabulary_.items()},'idf':word.idf_.tolist()},'char':{'vocab':{k:int(v) for k,v in char.vocabulary_.items()},'idf':char.idf_.tolist()},'coef':coef.tolist(),'intercept':inter.tolist(),'temperature':scores.get('temperature',1),'threshold':scores.get('validation_escalation_threshold'),'target':target}
 assert len(labels)==len(coef) and coef.shape[1]==len(word.idf_)+len(char.idf_)
 models[target]=m;audit[target]={'class_labels':labels,'class_support':{s:dict(__import__('collections').Counter(r[target] or 'none' for r in rs)) for s,rs in rows.items()},'calibration':{}}
 for split,rs in rows.items():
  x=[r['question'] for r in rs];y=[r[target] or 'none' for r in rs];pred=model.predict(x);acc=float(accuracy_score(y,pred));f1=float(precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[2]);audit[target][split]={'accuracy':acc,'macro_f1':f1,'cases':len(rs)}
  if split!='training':
   given=scores['validation' if split=='validation' else 'independent_test'];assert abs(given['accuracy']-acc)<1e-9 and abs(given['macro_f1']-f1)<1e-9
   audit[target]['calibration'][split]={'before':calibration(y,probs(model,x,1),labels),'after':calibration(y,probs(model,x,m['temperature']),labels)}
 import sys
 sys.path.insert(0,str(root));from backend.app.intent import _predict_model
 assert [_predict_model(q,m)['label'] for q in x[:75]]==list(pred[:75]),target
 audit[target]['pure_python_parity_cases']=75
 print(target,'reproduced reported metrics and compatible JSON predictions',flush=True)
(out/'models.json').write_text(json.dumps(models,separators=(',',':')))
(out/'measured_training_report.json').write_text(json.dumps(report,indent=2))
(out/'compatibility_audit.json').write_text(json.dumps({'targets':audit,'reported_metrics_reproduced':True,'pickle_loaded_only_in_offline_importer':True,'runtime_format':'validated JSON; no joblib deserialization in server','dataset_sha256':{s:hashlib.sha256((dataset/(s+'_dataset.csv')).read_bytes()).hexdigest() for s in rows},'dataset_review_pending':4050,'deployment_eligible':False,'warnings':['Risk training has zero high-risk examples; testing covers low and medium but no high risk. Its 100% score does not establish high-risk safety.','Unseen final-test labels include document_calculation, simple_interest, rag-local-calc and retrieval+math capabilities.','Calibration is request classification only; it does not calibrate answer correctness.']},indent=2))
(out/'manifest.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(args.archive.read_bytes()).hexdigest(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.json') if p.name!='manifest.json'},'production_activated':False},indent=2))
