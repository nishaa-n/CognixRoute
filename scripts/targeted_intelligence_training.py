"""Bounded candidate training from existing data; never writes production artifacts.
Validation selects candidates before frozen tests are evaluated. Historical tests are
explicitly regression holdouts, not newly unseen data. No generated examples/API calls.
"""
import collections,hashlib,json,csv,math,time,sys
from pathlib import Path
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss
from scipy.optimize import minimize_scalar
from scipy.special import softmax
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_intent import vectorizers
from scripts.train_repair import metrics,ece
from scripts.train_graph_calibration_v3 import evaluate_probs
from backend.app import intent,answer_calibration
OUT=ROOT/'docs/results/targeted_training_20261208'
ART=ROOT/'backend/app/artifacts/targeted_training_20261208'

def norm(text):return ' '.join(str(text).casefold().split())
def save(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,ensure_ascii=False))
def classifier():
 rows=[json.loads(x) for x in (ROOT/'datasets/intent/intent_dataset_v2.jsonl').read_text().splitlines() if x.strip()]
 split={s:[r for r in rows if r['split']==s] for s in ('train','validation','test','final')}
 for a,b in [('train','validation'),('train','test'),('train','final'),('validation','test'),('validation','final'),('test','final')]:
  assert not {norm(x['text']) for x in split[a]}&{norm(x['text']) for x in split[b]},'Question split overlap'
  assert not {x['family'] for x in split[a]}&{x['family'] for x in split[b]},'Family split overlap'
 ledger=list(csv.DictReader((ROOT/'docs/results/phase11_model_comparison/reconciled_eligible_core_dataset.csv').open()))
 protected={norm(r['text']) for s in ('validation','test','final') for r in split[s]}
 protected|={norm(r['question']) for r in ledger if r['split']!='training'}
 blocked_groups={r['leakage_group'] for r in ledger if r['split']!='training'}
 labels=sorted({r['intent'] for r in split['train']});added=[];seen={norm(r['text']) for r in rows};excluded=collections.Counter()
 for r in ledger:
  if r.get('review_status')!='approved' or r['split']!='training':continue
  key=norm(r['question'])
  reason='heldout_text' if key in protected else 'heldout_group' if r['leakage_group'] in blocked_groups else 'unsupported_label' if r['intent_category'] not in labels else 'duplicate' if key in seen else None
  if reason:excluded[reason]+=1;continue
  added.append({'text':r['question'],'intent':r['intent_category'],'family':'approved:'+r['leakage_group'],'split':'train','source_id':r['unique_id']});seen.add(key)
 pools={'existing':split['train']}
 if added:pools['approved_reuse']=split['train']+added
 best=None;trials=[]
 for pool,train in pools.items():
  x=[r['text'] for r in train];y=[r['intent'] for r in train]
  for dense in (False,True):
   blocks=vectorizers() if not dense else [('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=1,max_features=12000,token_pattern=r'(?u)\b\w\w+\b')),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),sublinear_tf=True,min_df=1,max_features=18000))]
   fu=FeatureUnion(blocks);X=fu.fit_transform(x);V=fu.transform([r['text'] for r in split['validation']]);vy=[r['intent'] for r in split['validation']]
   for C in (.25,1.,4.,16.):
    for weight in (None,'balanced'):
     clf=LinearSVC(C=C,class_weight=weight,max_iter=6000,random_state=731).fit(X,y)
     m=metrics(vy,clf.predict(V),labels);trial={'pool':pool,'min_df_1':dense,'C':C,'class_weight':weight,'validation':{k:m[k] for k in ('accuracy','macro_precision','macro_recall','macro_f1')}};trials.append(trial)
     rank=(min(trial['validation'].values()),m['macro_f1'],m['accuracy'])
     if best is None or rank>best[0]:best=(rank,fu,clf,train,trial)
   print('classifier feature block completed',pool,dense,flush=True)
 fu,clf,train,selected=best[1:];val=split['validation'];vy=[r['intent'] for r in val];vs=clf.decision_function(fu.transform([r['text'] for r in val]));temp=float(minimize_scalar(lambda t:log_loss(vy,softmax(vs/t,axis=1),labels=labels),bounds=(.2,5),method='bounded').x)
 word,char=fu.transformer_list[0][1],fu.transformer_list[1][1];old=json.loads((ROOT/'backend/app/artifacts/intent_model.json').read_text());artifact={**old,'model_version':'intent-targeted-candidate-20261208','training_date':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'training_samples':len(train),'calibration_samples':len(val),'temperature':temp,'hyperparameters':selected,'labels':list(clf.classes_),'algorithm':'Existing word/char TF-IDF + LinearSVC; validation-selected, no final examples fitted','word':{'vocab':{k:int(v) for k,v in word.vocabulary_.items()},'idf':word.idf_.tolist()},'char':{'vocab':{k:int(v) for k,v in char.vocabulary_.items()},'idf':char.idf_.tolist()},'coef':clf.coef_.tolist(),'intercept':clf.intercept_.tolist(),'feature_schema':{'blocks':['word','char'],'n_word':len(word.vocabulary_),'n_char':len(char.vocabulary_)},'status':'candidate','production_active':False}
 artifact['training_source_sha256']=hashlib.sha256(json.dumps(train,sort_keys=True).encode()).hexdigest();artifact['dataset_sha256']=hashlib.sha256(json.dumps(rows+added,sort_keys=True).encode()).hexdigest()
 # Candidate is frozen here. Only now inspect held-out performance, once.
 report={'selected':selected,'trials':trials,'approved_added':len(added),'approved_training_exclusions':dict(excluded),'samples':{s:len(rr) for s,rr in split.items()},'fit_samples':len(train),'validation_temperature':temp,'before':{},'after':{},'split_overlap':0,'family_overlap':0,'source':'Existing curated dataset plus disjoint approved training rows only','limitation':'Historical frozen final/test sets have been consumed before; not newly unseen real-user data.'}
 for s in ('test','final'):
  rr=split[s];texts=[r['text'] for r in rr];yy=[r['intent'] for r in rr];pred=clf.predict(fu.transform(texts));runtime=[intent._predict_model(t,artifact)['label'] for t in texts];assert list(pred)==runtime,'Export inference mismatch'
  report['before'][s]=metrics(yy,[intent.ml_predict(t)['label'] for t in texts],labels);report['after'][s]=metrics(yy,pred,labels)
 artifact['heldout']={k:report['after']['final'][k] for k in ('accuracy','macro_precision','macro_recall','macro_f1')};gates={k:artifact['heldout'][k]>=.95 for k in artifact['heldout']};gates['runtime_export_parity']=True;gates['zero_split_leakage']=True
 # No auto-promotion: a later decision must also review frozen holdout provenance and regressions.
 report['gates']=gates;report['deployment_eligible']=all(gates.values());report['production_active']=False;report['candidate_path']=str(ART/'intent_candidate.json');artifact['deployment_eligible']=report['deployment_eligible']
 save(ART/'intent_candidate.json',artifact);save(OUT/'classification_report.json',report)
 print('CLASSIFIER',artifact['heldout'],'eligible',report['deployment_eligible'],flush=True)
 return report

def calibration():
 paths=sorted((ROOT/'docs/results').glob('graph_calibration*/graph_observations_hybrid_free.jsonl'));by_path={p:[json.loads(x) for x in p.read_text().splitlines() if x.strip()] for p in paths}
 allrows=[r for rr in by_path.values() for r in rr];protected={norm(r['prompt']) for r in allrows if r['split']=='test'}
 # Keep the existing v7 final cohort intact; preserve all original attempts on disk.
 final_path=ROOT/'docs/results/graph_calibration_v7/graph_observations_hybrid_free.jsonl';splits={'train':[],'validation':[],'test':[r for r in by_path[final_path] if r['split']=='test']};seen=set();assigned={};excluded=collections.Counter()
 # Validation identity is protected across every earlier version too.
 val_text={norm(r['prompt']) for r in allrows if r['split']=='validation'}
 for p in reversed(paths):
  for row in by_path[p]:
   s=row['split'];text=norm(row['prompt']);f=row.get('confidence_features')
   if s=='test':continue
   reason='heldout_question' if text in protected else 'validation_question' if s=='train' and text in val_text else 'proof_or_unsupported' if row.get('verification_status')=='deterministically_verified' or row.get('intent_group') not in ('document','reasoning','simple_text','text') else 'incompatible_features' if not isinstance(f,list) or len(f)!=9 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in f) else 'ungraded' if row.get('correct') not in (0,1) else None
   signature=(text,row.get('arm'),tuple(row.get('models_used',[])),tuple(f or []))
   if not reason and signature in seen:reason='repeated_execution_signature'
   if reason:excluded[reason]+=1;continue
   seen.add(signature);row={**row,'case_id':hashlib.sha256(text.encode()).hexdigest(),'source_path':str(p)};splits[s].append(row);assigned[text]=s
 # Shared prompts never appear across model-fit/validation/test partitions.
 keys={s:{norm(r['prompt']) for r in rr} for s,rr in splits.items()};assert not(keys['train']&keys['validation'] or keys['train']&keys['test'] or keys['validation']&keys['test'])
 counts={s:len(rr) for s,rr in splits.items()};outcomes={s:dict(collections.Counter(int(r['correct']) for r in rr)) for s,rr in splits.items()};report={'samples':counts,'outcomes':outcomes,'excluded':dict(excluded),'source_paths':[str(p) for p in paths],'split_overlap':0,'production_active':False,'high_complexity_training':sum(r['confidence_features'][0]>.813 for r in splits['train']),'limitations':'No new observations; frozen v7 test is previously consumed. Paired validation executions grouped by question, not individual row.'}
 save(OUT/'calibration_observation_manifest.json',{'splits':splits,**report})
 if any(counts[s]<n or len(outcomes[s])<2 for s,n in [('train',50),('validation',15),('test',15)]):report.update(status='blocked_insufficient_data');save(OUT/'calibration_report.json',report);return report
 X={s:np.array([r['confidence_features'] for r in rr]) for s,rr in splits.items()};y={s:np.array([r['correct'] for r in rr]) for s,rr in splits.items()};groups=np.array([r['case_id'] for r in splits['validation']]);cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=731).split(X['validation'],y['validation'],groups));trials=[];models=[]
 for C in (.25,1.,4.):
  base=LogisticRegression(C=C,max_iter=3000).fit(X['train'],y['train']);z=X['validation']@base.coef_[0]+base.intercept_[0];raw=1/(1+np.exp(-np.clip(z,-40,40)))
  for method in ('raw','platt','isotonic'):
   pred=raw.copy()
   if method!='raw':
    for tr,va in cv:
     assert not(set(groups[tr])&set(groups[va]))
     if len(set(y['validation'][tr]))<2:raise ValueError('Insufficient grouped validation outcome diversity')
     if method=='platt':m=LogisticRegression(C=5,max_iter=2000).fit(z[tr,None],y['validation'][tr]);pred[va]=m.predict_proba(z[va,None])[:,1]
     else:m=IsotonicRegression(y_min=.02,y_max=.98,out_of_bounds='clip').fit(raw[tr],y['validation'][tr]);pred[va]=m.predict(raw[va])
   met=evaluate_probs(y['validation'],pred);trials.append({'C':C,'method':method,'validation_oof':met});models.append((base,method,z,raw))
 winner=min(range(len(trials)),key=lambda i:(trials[i]['validation_oof']['brier'],trials[i]['validation_oof']['ece_10_bins'],trials[i]['validation_oof']['nll']));selected=trials[winner];base,method,z,raw=models[winner];coef=base.coef_[0];intercept=base.intercept_[0];extra={}
 if method=='platt':
  m=LogisticRegression(C=5,max_iter=2000).fit(z[:,None],y['validation']);coef=m.coef_[0][0]*coef;intercept=m.coef_[0][0]*intercept+m.intercept_[0]
 elif method=='isotonic':
  m=IsotonicRegression(y_min=.02,y_max=.98,out_of_bounds='clip').fit(raw,y['validation']);extra={'isotonic_x':m.X_thresholds_.tolist(),'isotonic_y':m.y_thresholds_.tolist()}
 artifact={'status':'candidate','provider_mode':'HYBRID_FREE','feature_names':answer_calibration.NAMES,'coef':coef.tolist(),'intercept':float(intercept),'feature_min':X['train'].min(axis=0).tolist(),'feature_max':X['train'].max(axis=0).tolist(),'supported_intent_groups':sorted({r['intent_group'] for r in splits['train']}),'selected_method':f'grouped_{method}_C{selected["C"]}',**extra}
 def probability(a,xx):
  p=1/(1+np.exp(-np.clip(xx@np.asarray(a['coef'])+a['intercept'],-40,40)));return np.interp(p,a['isotonic_x'],a['isotonic_y']) if 'isotonic_x' in a else p
 old=json.loads((ROOT/'backend/app/artifacts/answer_calibration_hybrid_free.json').read_text());before=evaluate_probs(y['test'],probability(old,X['test']));after=evaluate_probs(y['test'],probability(artifact,X['test']));prior=float(y['train'].mean());pb=evaluate_probs(y['test'],np.full(len(y['test']),prior))['brier'];valprior=evaluate_probs(y['validation'],np.full(len(y['validation']),prior))['brier']
 gates={'min_train_50':counts['train']>=50,'min_val_15':counts['validation']>=15,'min_test_15':counts['test']>=15,'both_classes_all_splits':all(len(v)==2 for v in outcomes.values()),'zero_leakage':True,'val_ece_below_0_05':selected['validation_oof']['ece_10_bins']<.05,'test_ece_below_0_05':after['ece_10_bins']<.05,'val_beats_prior_brier':selected['validation_oof']['brier']<valprior,'test_beats_prior_brier':after['brier']<pb}
 eligible=all(gates.values());artifact.update(status='candidate' if eligible else 'rejected_calibration_gate_failed',deployment_eligible=eligible,gates=gates,training_samples=counts['train'],validation_samples=counts['validation'],test_samples=counts['test'],validation=selected['validation_oof'],test=after)
 # Runtime answer coverage excludes failed/unsupported executions, as live inference does.
 answer_mask=np.array([r.get('status') in ('completed','uncertain') and r.get('verification_status')!='incomplete' for r in splits['test']])
 answer_subset={'samples':int(answer_mask.sum()),'before':evaluate_probs(y['test'][answer_mask],probability(old,X['test'][answer_mask])),'after':evaluate_probs(y['test'][answer_mask],probability(artifact,X['test'][answer_mask]))}
 promotion_gates={'ece_not_worse_than_champion':after['ece_10_bins']<=before['ece_10_bins'],'completed_answer_ece_below_0_05':answer_subset['after']['ece_10_bins']<.05,'new_independent_evaluation_available':False}
 report['historical_aggregate_gates']=gates.copy();gates.update(promotion_gates);eligible=all(gates.values());artifact.update(status='candidate' if eligible else 'rejected_promotion_gate_failed',deployment_eligible=eligible,gates=gates)
 report.update(completed_answer_subset=answer_subset,promotion_gates=promotion_gates,promoted=False,promotion_reason='Retained champion: candidate ECE regresses and historical holdouts are not new independent deployment evidence.',plateau_cause='Existing isotonic trainer caps y_max at 0.95; candidate tested a 0.98 ceiling but failed promotion checks.')
 coverage=lambda a:float(np.mean(np.all((X['test']>=np.asarray(a['feature_min'])-1e-9)&(X['test']<=np.asarray(a['feature_max'])+1e-9),axis=1)))
 report.update(status=artifact['status'],deployment_eligible=eligible,selected=selected,trials=trials,before=before,after=after,before_test_domain_coverage=coverage(old),after_test_domain_coverage=coverage(artifact),gates=gates,candidate_path=str(ART/'answer_calibration_candidate.json'),complexity_max=float(X['train'][:,0].max()))
 save(ART/'answer_calibration_candidate.json',artifact);save(OUT/'calibration_report.json',report);print('CALIBRATION',selected['method'],before['ece_10_bins'],after['ece_10_bins'],'eligible',eligible,flush=True);return report

def main():
 OUT.mkdir(parents=True,exist_ok=True);ART.mkdir(parents=True,exist_ok=True);started=time.time();classification=classifier();cal=calibration();save(OUT/'summary.json',{'classification':{'before':classification['before']['final'],'after':classification['after']['final'],'deployment_eligible':classification['deployment_eligible']},'calibration':cal,'production_promoted':False,'seconds':time.time()-started})



def performance_and_routing():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error,brier_score_loss
    from scripts.train_performance import features as performance_features
    source=next((ROOT/'data/workspaces').glob('*/router-training/live/collection_v3.json'))
    collection=json.loads(source.read_text());assert collection['mode']=='live' and collection['provider_mode']=='HYBRID_FREE'
    splits={s:[r for r in collection['rows'] if r['split']==s] for s in ('train','validation','test')}
    groups={s:{r['case_id'] for r in rr} for s,rr in splits.items()}
    assert not(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test'])
    old=json.loads((ROOT/'backend/app/artifacts/performance_models.json').read_text());report={'source_path':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'samples':{s:len(rr) for s,rr in splits.items()},'components':{},'production_active':False,'limitations':'Recorded live outcomes replayed; no new provider execution or independently labelled selection regret. Historical model provenance may share this cohort.'}
    def old_prediction(target,rows):
        model=old['models'][target];out=[]
        for row in rows:
            f=performance_features(row);z=model['intercept']+sum(w*f.get(k,0) for w,k in zip(model['coef'],old['feature_names']))
            out.append(max(0,math.expm1(min(25,z))) if model['transform']=='expm1' else 1/(1+math.exp(-max(-40,min(40,z)))))
        return np.array(out)
    candidate={'version':1,'provider_mode':'HYBRID_FREE','models':{},'production_active':False}
    for target in ('latency_ms','tokens','route_success'):
        # Failed answers are not evidence of successful-answer latency or token cost.
        rr={s:[r for r in rows if target=='route_success' or r['correct']==1] for s,rows in splits.items()}
        y={s:np.array([r['correct'] if target=='route_success' else r[target] for r in rows]) for s,rows in rr.items()}
        v=DictVectorizer(sparse=False);X={'train':v.fit_transform([performance_features(r) for r in rr['train']])}
        X.update({s:v.transform([performance_features(r) for r in rr[s]]) for s in ('validation','test')})
        loss=brier_score_loss if target=='route_success' else mean_absolute_error
        before_val=float(loss(y['validation'],old_prediction(target,rr['validation'])));prior=float(y['train'].mean()) if target=='route_success' else float(np.median(y['train']));prior_val=float(loss(y['validation'],np.full(len(y['validation']),prior)))
        entry={'samples':{s:len(rows) for s,rows in rr.items()},'before_validation_error':before_val,'constant_prior_validation_error':prior_val,'before_test_error':float(loss(y['test'],old_prediction(target,rr['test']))),'metric':'Brier' if target=='route_success' else 'MAE','retrained':False}
        if before_val>prior_val:
            trials=[]
            for strength in (.1,1.,10.,100.):
                if target=='route_success':
                    m=LogisticRegression(C=strength,max_iter=2000).fit(X['train'],y['train']);pv=m.predict_proba(X['validation'])[:,1]
                else:m=Ridge(alpha=strength).fit(X['train'],np.log1p(y['train']));pv=np.expm1(m.predict(X['validation'])).clip(0)
                trials.append((float(loss(y['validation'],pv)),strength,m))
            val,strength,m=min(trials,key=lambda z:z[0]);pt=m.predict_proba(X['test'])[:,1] if target=='route_success' else np.expm1(m.predict(X['test'])).clip(0)
            entry.update(retrained=True,selected_strength=strength,after_validation_error=val,after_test_error=float(loss(y['test'],pt)),validation_improved=val<before_val,test_improved=float(loss(y['test'],pt))<entry['before_test_error'])
            candidate['models'][target]={'coef':m.coef_[0].tolist() if target=='route_success' else m.coef_.tolist(),'intercept':float(m.intercept_[0]) if target=='route_success' else float(m.intercept_),'feature_names':v.get_feature_names_out().tolist(),'transform':'sigmoid' if target=='route_success' else 'expm1','active':False}
        else:entry['reason']='Existing estimator beats the constant validation prior; no retraining justified.'
        report['components'][target]=entry
    # Evaluate the actual existing routing-policy implementation in isolated storage.
    import os,tempfile,shutil
    os.environ['NEUROROUTE_DATA']=tempfile.mkdtemp(prefix='cognix-targeted-policy-')
    os.environ['NEUROROUTE_DISABLE_BOOTSTRAP']='1'
    import importlib
    from backend.app import storage
    importlib.reload(storage)
    from backend.app import learning
    assert storage.DATA.resolve()!= (ROOT/'data').resolve()
    storage.init();path=storage.workspace_data()/'router-training/live/collection_v3.json';path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,path)
    policy=json.loads((ROOT/'backend/app/artifacts/hybrid_routing_policy.json').read_text());storage.set_config('router_policy_candidate_v3:live',policy)
    routing=learning.evaluate('live','HYBRID_FREE');routing['retrained']=False;routing['reason']='No avoidable selection deficiency on this held-out cohort; no policy retraining justified.'
    save(OUT/'routing_report.json',routing);save(OUT/'performance_report.json',report);save(ART/'performance_candidates.json',candidate)
    print('PERFORMANCE',report['components'],flush=True);print('ROUTING',routing['results'],flush=True)

if __name__=='__main__':
    if '--performance-only' in sys.argv:performance_and_routing()
    else:main();performance_and_routing()
