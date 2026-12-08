"""Opt-in Colab research candidates. Production defaults and safety rules always win."""
import json,hashlib,math
from pathlib import Path
from functools import lru_cache
from . import intent
ROOT=Path(__file__).parent/'artifacts'/'experimental_colab'
TARGETS=('intent_category','complexity_level','risk_level','required_capabilities','expected_execution_pathway','preferred_model_or_tool')
CAPS={'math','conversion','statistics','metadata','retrieval','vision','audio','generation','verification','date_time','text_processing'}

def read(name,default=None):
 try:return json.loads((ROOT/name).read_text())
 except (OSError,ValueError):return default

def _valid_api_candidate(model):
 return isinstance(model,dict) and isinstance(model.get('features'),list) and isinstance(model.get('coef'),list) and len(model['features'])==len(model['coef']) and isinstance(model.get('intercept'),(int,float)) and math.isfinite(model['intercept']) and all(isinstance(c,(int,float)) and math.isfinite(c) for c in model['coef']) and model.get('transform') in ('expm1','sigmoid')

def predict_api_performance(model_id,purpose,complexity,prompt_chars,max_output_tokens=384):
 candidates=read('api_performance_candidates.json',{}) or {}
 if not candidates:return {}
 row={'model='+str(model_id):1,'purpose='+str(purpose):1,'complexity='+str(complexity):1,f'mp={model_id}|{purpose}':1,f'mc={model_id}|{complexity}':1,'prompt_chars':float(prompt_chars),'max_output_tokens':float(max_output_tokens)}
 out={}
 for name,m in candidates.items():
  if not _valid_api_candidate(m):continue
  z=float(m['intercept'])+sum(float(c)*row.get(f,0.0) for f,c in zip(m['features'],m['coef']))
  val=max(0.0,math.expm1(min(25.0,z))) if m['transform']=='expm1' else 1.0/(1.0+math.exp(-max(-40.0,min(40.0,z))))
  out[name]={'value':round(val,4),'active':bool(m.get('active',False)),'provisional':not bool(m.get('active',False))}
 return out

def status():
 report=read('measured_training_report.json',{})
 audit=read('compatibility_audit.json',{})
 review=read('review_audit_summary.json',{})
 api_report=read('api_performance_training_report.json',{})
 api_cands=read('api_performance_candidates.json',{}) or {}
 valid_api=[k for k,v in api_cands.items() if _valid_api_candidate(v)]
 pending=max(report.get('pending_review_labels',0),review.get('pending_review_labels',0))
 summaries={}
 for target,scores in report.get('results',{}).items():
  measured=audit.get('targets',{}).get(target,{})
  summaries[target]={'training':measured.get('training'),'validation':scores.get('validation'),'testing':scores.get('independent_test'),'calibration':measured.get('calibration'),'temperature':scores.get('temperature'),'threshold':scores.get('validation_escalation_threshold'),'unseen_test_labels':scores.get('unseen_test_labels',[]),'class_support':measured.get('class_support')}
 evidence=read('api_performance_e2e_report.json',{}) or read('followup_e2e_report.json',{}) or read('independent_e2e_report.json',{})
 target_results=report.get('results',{})
 quality=bool(target_results) and all((v.get('independent_test') or {}).get('accuracy',0)>=.95 and (v.get('independent_test') or {}).get('macro_f1',0)>=.95 for v in target_results.values())
 risk_support=audit.get('targets',{}).get('risk_level',{}).get('class_support',{})
 gates={'declared_eligible':report.get('deployment_eligible') is True,'labels_reviewed':pending==0,'compatibility':audit.get('reported_metrics_reproduced') is True,'classification_quality':quality,'high_risk_training_and_test_coverage':all(risk_support.get(split,{}).get('high',0)>0 for split in ('training','testing')),'independent_e2e':(evidence.get('summary',{}).get('experimental',{}).get('answer_accuracy') or 0)>=.95 and (evidence.get('summary',{}).get('experimental',{}).get('failure_rate') or 0)==0}
 return {'promotion_gates':gates,'independent_e2e':evidence,'status':'Provisional' if report else 'Unavailable','experimental_available':bool(report and (ROOT/'models.json').exists() and audit.get('reported_metrics_reproduced')),'deployment_eligible':all(gates.values()),'production_active':False,'pending_review_labels':pending,'training_examples':report.get('dataset_counts',{}).get('training'),'validation_examples':report.get('dataset_counts',{}).get('validation'),'testing_examples':report.get('dataset_counts',{}).get('testing'),'reported_deployment_eligible':report.get('deployment_eligible',False),'reason':'Production activation is blocked: pending label/routing review, incomplete high-risk/class coverage, and independent experimental acceptance gates.','targets':summaries,'warnings':audit.get('warnings',[]),'review':review,'pending_answer_review':read('pending_answer_review_report.json',{}),'api_performance_training':api_report,'api_performance_candidates':{'estimators':valid_api,'active':any(api_cands.get(k,{}).get('active') for k in valid_api),'provisional':True},'references':read('reference_manifest.json',{}),'answer_calibration':read('answer_calibration_candidate_status.json',{'status':'Awaiting separate verified execution observations; classifier temperatures are not answer calibration.'})}

@lru_cache(maxsize=1)
def _load(stamp):
 manifest=read('manifest.json',{})
 raw=(ROOT/'models.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=manifest.get('files',{}).get('models.json'):raise ValueError('Experimental model integrity check failed')
 models=json.loads(raw)
 for target in TARGETS:
  model=models[target];dim=len(model['word']['idf'])+len(model['char']['idf'])
  if not 1<=len(model['labels'])<=100 or dim>30000:raise ValueError('Experimental model shape invalid')
  if len(model['coef'])!=len(model['labels']) or any(len(row)!=dim for row in model['coef']):raise ValueError('Experimental coefficient shape invalid')
  if not math.isfinite(model['temperature']) or model['temperature']<=0:raise ValueError('Experimental temperature invalid')
 return models

def predict(prompt):
 models=_load((ROOT/'models.json').stat().st_mtime_ns)
 return {target:{**intent._predict_model(prompt,model),'threshold':model.get('threshold'),'kind':'request-label confidence; not answer correctness'} for target,model in models.items()}

def accepted(pred):return isinstance(pred.get('threshold'),(int,float)) and pred['confidence']>=pred['threshold']

def analyze(req,base,attachments,has_documents,indexed_documents):
 if req.routing_mode!='experimental' or req.baseline:return base
 protected=base['intent'] in intent.DETERMINISTIC or base['intent'] in ('multi_tool','ambiguous','unsupported_current','metadata') or base.get('source')!='classifier' or base.get('risk')=='high'
 if protected:return {**base,'experimental':{'status':'Provisional opt-in; protected production rules','predictions':{},'accepted_targets':[],'production_fallback':True,'fallback_reasons':['Deterministic/modality/evidence/safety analysis retained; no candidate scoring needed.']}}
 try:predictions=predict(req.prompt)
 except Exception as error:return {**base,'experimental':{'status':'Fallback','reason':type(error).__name__+': candidate unavailable or invalid','production_fallback':True}}
 result=dict(base);used=[];reasons=[]
 protected=base['intent'] in intent.DETERMINISTIC or base['intent'] in ('multi_tool','ambiguous','unsupported_current','metadata') or base.get('source')!='classifier' or base.get('risk')=='high'
 if protected:reasons.append('Deterministic, modality, evidence, ambiguity and high-risk structural rules are protected.')
 else:
  p=predictions['intent_category']
  if accepted(p) and p['label'] in intent.GROUP and p['label'] not in intent.DETERMINISTIC and p['label'] not in ('multi_tool','metadata'):
   result=intent.classify(req.prompt,attachments,has_documents,indexed_documents,classifier_prediction=p);used.append('intent_category')
  else:reasons.append('Intent below threshold, unsupported, or deterministic without a validated parse; production analysis retained.')
  complexity=predictions['complexity_level'];order={'simple':0,'moderate':1,'complex':2,'high-risk':3}
  if accepted(complexity) and order.get(complexity['label'],-1)>order.get(result['complexity'],3):result.update(complexity=complexity['label'],category=complexity['label']);used.append('complexity_level')
  risk=predictions['risk_level']
  if accepted(risk) and risk['label']=='high':result.update(risk='high',complexity='high-risk',category='high-risk',intent='high_risk',group='reasoning',verification='independent_model',operation='high_risk');used.append('risk_level')
  cp=predictions['required_capabilities']
  if accepted(cp):
   try:
    caps=json.loads(cp['label']);assert isinstance(caps,list) and set(caps)<=CAPS
    eligible=[c for c in caps if c not in ('vision','audio','retrieval','statistics','metadata','conversion','math') or c in base['capabilities']]
    result['capabilities']=list(dict.fromkeys(result['capabilities']+eligible));used.append('required_capabilities')
   except (ValueError,AssertionError,TypeError):reasons.append('Invalid capability prediction ignored.')
 # Never suppress existing requirements or lower risk, verification or structural complexity.
 result['capabilities']=list(dict.fromkeys(base['capabilities']+result['capabilities']))
 result['tools']=list(dict.fromkeys(base['tools']+result['tools']))
 if base.get('risk')=='high':result.update(risk='high',complexity='high-risk',category='high-risk')
 refs=read('validated_prompt_examples.json',[])
 hint=next((r for r in refs if r['question']==req.prompt),None)
 result['experimental']={'status':'Provisional opt-in','predictions':predictions,'accepted_targets':used,'fallback_reasons':reasons,'production_fallback':not bool(used),'route_hint':hint.get('expected_execution_pathway') if hint else None,'answer_confidence_not_calibrated_by_these_models':True}
 return result

def choose(analysis,feasible):
 info=analysis.get('experimental',{})
 estimates={}
 for cand in feasible:
  nodes=cand['graph'].nodes
  model_nodes=[n for n in nodes if n.kind=='model' and n.model]
  if model_nodes:
   mnode=model_nodes[0]
   pred=predict_api_performance(mnode.model,mnode.params.get('purpose',analysis.get('group','factual')),analysis.get('complexity','simple'),len(analysis.get('rationale','')),mnode.max_tokens)
   if pred:estimates[cand['id']]={'model':mnode.model,**pred}
 if estimates and isinstance(info,dict):
  info['api_performance_estimates']=estimates
 p=info.get('predictions',{}).get('expected_execution_pathway',{})
 if analysis['intent'] in intent.DETERMINISTIC or analysis['intent'] in ('multi_tool','metadata','ambiguous','unsupported_current'):return None
 route=info.get('route_hint') or (p.get('label') if accepted(p) else None)
 component=info.get('predictions',{}).get('preferred_model_or_tool',{})
 # Both route and component predictions must pass their own classification thresholds.
 if not route or not accepted(component):return None
 for candidate in feasible:
  if candidate['id']==route and component.get('label') in {n.component for n in candidate['graph'].nodes}:
   if candidate is not feasible[0] and analysis.get('complexity')=='simple':
    info.setdefault('fallback_reasons',[]).append('Unvalidated candidate cannot escalate a simple request beyond the existing feasible planner choice.');return None
   info.update(selected_experimental_route=route,selected_preferred_component=component.get('label'));return candidate
 info.setdefault('fallback_reasons',[]).append('Preferred route is not feasible; existing capability/budget/availability planner retained.')
 return None


def retrieve(query,reference_ids,k=5):
 """Explicit source-checked TRAIN PDFs only; no global RAG index or answer-label leakage."""
 from . import storage
 allowed={r['id']:r for r in read('validated_rag_references.json',[]) if r.get('split')=='training'}
 if any(i not in allowed for i in reference_ids):raise LookupError('Experimental reference not found in validated training-source allowlist')
 terms=set(storage.query_terms(query));hits=[]
 for key in reference_ids:
  r=allowed[key];overlap=len(terms & set(storage.query_terms(r['text'])))/(len(terms) or 1)
  hits.append({'document_id':'experimental:'+key,'chunk_id':'experimental:'+key+':0','name':r['name'],'page':1,'section':None,'chunk':0,'text':r['text'],'relevance':overlap,'semantic_method':'explicit experimental source; lexical overlap','citation':f"[{r['name']}, p. 1]"})
 return sorted(hits,key=lambda h:h['relevance'],reverse=True)[:k]
