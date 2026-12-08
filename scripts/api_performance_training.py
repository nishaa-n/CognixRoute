"""Bounded real-provider collection and offline experimental candidate fitting.
No production policy writes, no generated accuracy, no hidden model retries.
"""
import argparse,asyncio,csv,hashlib,json,math,os,re,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def cases():
    from fractions import Fraction
    # Frozen task families never cross train/validation/test. All providers see identical inputs.
    families=[
      ('addition','train','factual',lambda i:(f'What is {137+i} plus {286+i*3}?',137+i+286+i*3)),
      ('rectangle','train','reasoning',lambda i:(f'A rectangle measures {12+i} m by {7+i} m. Give its area in square meters.',(12+i)*(7+i))),
      ('interest','train','reasoning',lambda i:(f'Give simple interest only on INR {2000+i*100} at 5% yearly for 2 years.',(2000+i*100)*.1)),
      ('evidence_receipts','train','document',lambda i:(f'QUESTION: How many days are allowed for receipts?\nEVIDENCE:\n[policy.txt] Receipts are due within {17+i} days.',17+i)),
      ('multiply','validation','factual',lambda i:(f'What is {17+i} multiplied by {23+i}?',(17+i)*(23+i))),
      ('conversion','validation','factual',lambda i:(f'Convert {1.25+i/4} kilometers to meters.',(1.25+i/4)*1000)),
      ('median','validation','reasoning',lambda i:(f'Find the median of [{3+i},{8+i},{14+i},{29+i}].',11+i)),
      ('evidence_leave','validation','document',lambda i:(f'QUESTION: How many annual leave days?\nEVIDENCE:\n[handbook.txt] Staff receive {21+i} annual leave days.',21+i)),
      ('subtraction','test','factual',lambda i:(f'Calculate {971+i*3} minus {359+i}.',971+i*3-359-i)),
      ('percentage','test','reasoning',lambda i:(f'What is 12% of {1500+i*100}?',(1500+i*100)*.12)),
      ('tax','test','reasoning',lambda i:(f'Give the total of INR {3000+i*100} plus 18% GST.',float(Fraction(3000+i*100)*Fraction(118,100)))),
      ('evidence_retention','test','document',lambda i:(f'QUESTION: How many months are records retained?\nEVIDENCE:\n[records.txt] Records are retained for {15+i} months.',15+i)),
    ]
    extra_training=[
      ('perimeter','train','reasoning',lambda i:(f'A square has side {8+i} m. What is its perimeter in meters?',4*(8+i))),
      ('balance','train','reasoning',lambda i:(f'You have INR {900+i*10}, spend INR 125, then receive INR 45. What is the balance?',900+i*10-125+45)),
      ('packs','train','reasoning',lambda i:(f'There are {6+i} packs with 9 pencils each. How many pencils in total?',(6+i)*9)),
      ('evidence_fee','train','document',lambda i:(f'QUESTION: What is the membership fee?\nEVIDENCE:\n[fees.txt] The membership fee is INR {400+i*10}.',400+i*10)),
    ]
    rows=[]
    for i in range(8):
      for j in range(4):
       for family,split,purpose,fn in (families[j],extra_training[j],families[j+4],families[j+8]):
        q,v=fn(i)
        rows.append({'id':f'api-{family}-{i}','family':family,'split':split,'prompt':q,'purpose':purpose,'expected':{'type':'numeric','value':v,'tolerance':1e-7},'validated':True,'validation_basis':'Independent integer/rational reference or literal constructed document field','required_capabilities':['retrieval'] if purpose=='document' else ['generation'],'risk':'low','complexity':'moderate' if purpose=='reasoning' else 'simple'})
    return rows

def features(r):
    m=r['model']; p=r['purpose']; c=r.get('complexity','simple')
    return {'model='+m:1,'purpose='+p:1,'complexity='+c:1,f'mp={m}|{p}':1,f'mc={m}|{c}':1,'prompt_chars':len(r['prompt']),'max_output_tokens':r.get('max_output_tokens',192)}

def answer_features(r):
    # No expected answer, correctness label, reference routing label, or self-reported confidence.
    return {**features(r),'response_chars':len(r.get('answer','')),'completed':int(r['status']=='completed'),'numeric_parse':int(bool(re.search(r'\d',r.get('answer','')))),'citation_present':int(bool(re.search(r'\[[^\]]+\]',r.get('answer',''))))}

def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def audit_observations(rows,out):
    from backend.app import benchmarks
    audited=[]
    for original in rows:
        r=dict(original)
        if r.get('status')=='completed':
            grade=benchmarks.grade({'prompt':r['prompt'],'expected':r['expected']},{'answer':r['answer'],'status':r['status']})
            r['original_correct']=r['correct'];r['original_grading']=r.get('grading');r['correct']=bool(grade['correct']);r['grading']=grade
        audited.append(r)
    (out/'audited_api_observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in audited))
    report={}
    for provider in sorted({r['provider'] for r in audited}):
        rr=[r for r in audited if r['provider']==provider]
        report[provider]={'cases':len(rr),'answer_accuracy':sum(r['correct'] for r in rr)/len(rr),'corrected_grader_cases':sum(r.get('original_correct',r['correct'])!=r['correct'] for r in rr),'failure_rate':sum(r['status']!='completed' for r in rr)/len(rr),'timeout_rate':sum(r['status']=='timeout' for r in rr)/len(rr)}
    write_json(out/'audited_api_execution_report.json',{'providers':report,'original_records_preserved':True,'basis':'Uniform current numeric grader; final displayed LaTeX results take precedence over conversion factors. No reference targets changed.'})
    return audited

def fit(observations,out):
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge,LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error,brier_score_loss,log_loss
    rows=[r for r in observations if r.get('attempts',0)>0 and r.get('evaluated')]
    splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','test')}
    groups={s:{r['family'] for r in rr} for s,rr in splits.items()}
    assert not(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test'])
    report={'production_activated':False,'status':'Blocked: insufficient independent measured observations','split_counts':{s:len(rr) for s,rr in splits.items()},'models':{},'answer_calibration':{'status':'Blocked: require >=50 training, >=15 validation, >=15 test and both correctness classes in training/validation'},'data_basis':'Actual provider calls only; failed and timed-out attempts remain included','artifacts_provisional':True}
    artifacts={}
    if min(len(rr) for rr in splits.values())>=6 and len(splits['train'])>=12:
      vector=DictVectorizer(sparse=False);X={'train':vector.fit_transform([features(r) for r in splits['train']])}
      for s in ('validation','test'):X[s]=vector.transform([features(r) for r in splits[s]])
      # duration_ms across all evaluated provider attempts
      if any(r.get('duration_ms') is None for r in rows):
       report['models']['duration_ms']={'status':'Blocked: duration_ms incomplete'}
      else:
       y={s:np.array([r['duration_ms'] for r in rr],float) for s,rr in splits.items()}
       trials=[]
       for alpha in (1,10,100):
        m=Ridge(alpha=alpha).fit(X['train'],np.log1p(y['train']));error=mean_absolute_error(y['validation'],np.expm1(m.predict(X['validation'])).clip(0));trials.append((error,alpha,m))
       error,alpha,m=min(trials,key=lambda t:t[0]);prior=float(np.median(y['train']));baseline=float(mean_absolute_error(y['validation'],np.full(len(y['validation']),prior)))
       report['models']['duration_ms']={'validation_mae':float(error),'test_mae':float(mean_absolute_error(y['test'],np.expm1(m.predict(X['test'])).clip(0))),'constant_prior_validation_mae':baseline,'validation_improved':bool(error<baseline),'active':False}
       artifacts['duration_ms']={'features':vector.get_feature_names_out().tolist(),'coef':m.coef_.tolist(),'intercept':float(m.intercept_),'transform':'expm1','active':False}

      # tokens strictly on completed executions with genuine provider usage (never impute failed attempts as zero)
      comp_missing=sum(r.get('status')=='completed' and r.get('tokens') is None for r in rows)
      uncomp_excluded=sum(r.get('status')!='completed' and r.get('tokens') is None for r in rows)
      comp_splits={s:[r for r in rr if r.get('status')=='completed' and r.get('tokens') is not None] for s,rr in splits.items()}
      if comp_missing>0 or len(comp_splits['train'])<12 or min(len(comp_splits[s]) for s in ('validation','test'))<6:
       report['models']['tokens']={'status':'Blocked: provider usage incomplete; unknown values were not imputed as zero','completed_missing_usage':comp_missing,'excluded_uncompleted_attempts':uncomp_excluded}
      else:
       tv=DictVectorizer(sparse=False);Xt={'train':tv.fit_transform([features(r) for r in comp_splits['train']])}
       for s in ('validation','test'):Xt[s]=tv.transform([features(r) for r in comp_splits[s]])
       yt={s:np.array([r['tokens'] for r in rr],float) for s,rr in comp_splits.items()}
       trials=[]
       for alpha in (0.5,1,5,10,50,100):
        m=Ridge(alpha=alpha).fit(Xt['train'],np.log1p(yt['train']));error=mean_absolute_error(yt['validation'],np.expm1(m.predict(Xt['validation'])).clip(0));trials.append((error,alpha,m))
       error,alpha,m=min(trials,key=lambda t:t[0]);prior=float(np.median(yt['train']));baseline=float(mean_absolute_error(yt['validation'],np.full(len(yt['validation']),prior)))
       test_prior=float(mean_absolute_error(yt['test'],np.full(len(yt['test']),prior)))
       test_mae=float(mean_absolute_error(yt['test'],np.expm1(m.predict(Xt['test'])).clip(0)))
       report['models']['tokens']={'validation_mae':float(error),'test_mae':test_mae,'constant_prior_validation_mae':baseline,'constant_prior_test_mae':test_prior,'validation_improved':bool(error<baseline),'test_improved':bool(test_mae<test_prior),'completed_usage_counts':{s:len(rr) for s,rr in comp_splits.items()},'excluded_uncompleted_attempts':uncomp_excluded,'missing_usage_imputed_zero':0,'active':False}
       artifacts['tokens']={'features':tv.get_feature_names_out().tolist(),'coef':m.coef_.tolist(),'intercept':float(m.intercept_),'transform':'expm1','active':False}

      if len({r['correct'] for r in splits['train']})==2:
       y={s:np.array([int(r['correct']) for r in rr]) for s,rr in splits.items()}
       sc=StandardScaler().fit(X['train']);Xs={s:sc.transform(X[s]) for s in splits}
       prior=float(y['train'].mean());prior_val=float(brier_score_loss(y['validation'],np.full(len(y['validation']),prior)));prior_test=float(brier_score_loss(y['test'],np.full(len(y['test']),prior)))
       best_sel=None
       for C in (0.01,0.05,0.1,0.25,0.5,1.0,2.0):
        m=LogisticRegression(C=C,max_iter=3000).fit(Xs['train'],y['train'])
        p=m.predict_proba(Xs['validation'])[:,1];vb=float(brier_score_loss(y['validation'],p))
        if best_sel is None or vb<best_sel[0]:best_sel=(vb,C,m)
       vb,best_c,m=best_sel;pt=m.predict_proba(Xs['test'])[:,1];tb=float(brier_score_loss(y['test'],pt))
       # Unscale standardized linear weights back to raw feature space
       scale=np.where(sc.scale_==0,1.0,sc.scale_)
       raw_coef=(m.coef_[0]/scale).tolist()
       raw_intercept=float(m.intercept_[0]-np.sum(m.coef_[0]*sc.mean_/scale))
       report['models']['selection_correctness']={'selected_C':best_c,'validation_brier':vb,'prior_validation_brier':prior_val,'test_brier':tb,'prior_test_brier':prior_test,'validation_improved':bool(vb<prior_val),'test_improved':bool(tb<prior_test),'active':False}
       artifacts['selection_correctness']={'features':vector.get_feature_names_out().tolist(),'coef':raw_coef,'intercept':raw_intercept,'transform':'sigmoid','active':False}
      report['status']='Trained provisional estimators; production deployment remains blocked'
    if len(splits['train'])>=50 and len(splits['validation'])>=15 and len(splits['test'])>=15 and all(len({r['correct'] for r in splits[s]})==2 for s in ('train','validation')):
      v=DictVectorizer(sparse=False);x={s:None for s in splits};x['train']=v.fit_transform([answer_features(r) for r in splits['train']])
      for s in ('validation','test'):x[s]=v.transform([answer_features(r) for r in splits[s]])
      y={s:np.array([int(r['correct']) for r in rr]) for s,rr in splits.items()};m=LogisticRegression(max_iter=2000).fit(x['train'],y['train']);metrics={}
      for s in ('validation','test'):
       p=m.predict_proba(x[s])[:,1];ece=0
       for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        mask=(p>=a)&((p<b) if b<1 else (p<=b))
        if mask.any():ece+=float(mask.mean()*abs(p[mask].mean()-y[s][mask].mean()))
       metrics[s]={'brier':float(brier_score_loss(y[s],p)),'nll':float(log_loss(y[s],np.column_stack([1-p,p]),labels=[0,1])),'ece_10_bins':ece}
      report['answer_calibration']={'status':'Provisional held-out calibration measured; not activated','metrics':metrics,'active':False}
      artifacts['answer_calibration']={'features':v.get_feature_names_out().tolist(),'coef':m.coef_[0].tolist(),'intercept':float(m.intercept_[0]),'transform':'sigmoid','active':False}
    if 'selection_correctness' in artifacts and 'duration_ms' in artifacts:
      import statistics
      artifact=artifacts['selection_correctness'];latency=artifacts['duration_ms']
      def predict(model,r):
        f=features(r);z=model['intercept']+sum(c*f.get(name,0) for name,c in zip(model['features'],model['coef']))
        return 1/(1+math.exp(-max(-40,min(40,z)))) if model['transform']=='sigmoid' else max(0,math.expm1(min(25,z)))
      model_rows={}
      for r in splits['train']:model_rows.setdefault(r['model'],[]).append(r)
      # Fixed baseline chosen on training latency only, never held-out correctness.
      functional=[model for model,rr in model_rows.items() if len(rr)>=3 and any(r['status']=='completed' for r in rr)]
      fixed=min(functional,key=lambda model:statistics.median(r['duration_ms'] for r in model_rows[model])) if functional else None
      comparisons={}
      for split in ('validation','test'):
        grouped={}
        for r in splits[split]:grouped.setdefault(r['case_id'],{})[r['model']]=r
        common=set.intersection(*(set(x) for x in grouped.values())) if grouped else set()
        decisions=[]
        if fixed in common and len(common)>=2:
          for case_id,arms in grouped.items():
            chosen=max(common,key=lambda model:(predict(artifact,arms[model]),-predict(latency,arms[model])))
            selected=arms[chosen];baseline=arms[fixed]
            decisions.append({'case_id':case_id,'selected_model':chosen,'fixed_model':fixed,'adaptive_correct':selected['correct'],'fixed_correct':baseline['correct'],'adaptive_latency_ms':selected['duration_ms'],'fixed_latency_ms':baseline['duration_ms'],'adaptive_status':selected['status'],'fixed_status':baseline['status']})
        comparisons[split]={'cases':len(decisions),'adaptive_accuracy':sum(r['adaptive_correct'] for r in decisions)/len(decisions) if decisions else None,'fixed_accuracy':sum(r['fixed_correct'] for r in decisions)/len(decisions) if decisions else None,'adaptive_mean_latency_ms':statistics.mean(r['adaptive_latency_ms'] for r in decisions) if decisions else None,'fixed_mean_latency_ms':statistics.mean(r['fixed_latency_ms'] for r in decisions) if decisions else None,'decisions':decisions}
      report['heldout_selection_comparison']={'source':'Offline selection over matching actual provider executions; no simulated responses or timing; no new inference','fixed_baseline_selection':'Fastest median training latency among models with >=3 training observations and at least one completed response; held-out results not used for choosing baseline. All failures remain in provider reports.','selection_rule':'Highest predicted correctness, predicted latency breaks ties; no answer confidence claimed','results':comparisons}
    write_json(out/'api_performance_candidates.json',artifacts);write_json(out/'api_training_report.json',report)
    return report

async def collect(out,max_per_provider=12,min_interval=7,wall_seconds=600,confirm_free_accounts=False,max_output_tokens=384,target_providers=('gemini','groq','openrouter'),openrouter_model=None):
    assert 1<=max_per_provider<=36 and min_interval>=7 and 1<=wall_seconds<=3600 and 32<=max_output_tokens<=1024
    # Isolated data directory MUST precede imports: no production traces, counters, policies or calibration writes.
    from backend.app.configuration import load_environment
    load_environment();os.environ['NEUROROUTE_DATA']=tempfile.mkdtemp(prefix='cognix-api-measurements-')
    os.environ['FREE_TIER_ONLY']='true'
    if confirm_free_accounts:
        # Explicit operator confirmation applies only to this isolated collector process.
        for provider in ('GEMINI','GROQ'):
            key=os.getenv(provider+'_API_KEY','')
            if key:
                os.environ[provider+'_FREE_PLAN_CONFIRMED']='true'
                os.environ[provider+'_FREE_PLAN_FINGERPRINT']=hashlib.sha256(key.encode()).hexdigest()[:12]
    from backend.app import storage,providers,cloud_providers,benchmarks
    storage.init();providers.PROVIDER_MODE.set('HYBRID_FREE')
    await cloud_providers.discover();discovery=await providers.discover_models()
    gemini={m['id'] for m in discovery.get('models',[]) if 'generateContent' in m.get('methods',[])};configured=providers.all_models()
    selected={};blocked={}
    for provider in target_providers:
      candidates=[m for m in configured if providers.provider_name(m)==provider]
      eligible=[]
      for m in candidates:
       ok,reason=providers.availability(m)
       if provider=='gemini' and m not in gemini:ok=False;reason='Configured model absent from accessible generation catalog'
       if ok:eligible.append(m)
       else:blocked[m]=reason
      if eligible:
       if provider=='openrouter' and openrouter_model and openrouter_model in eligible:selected[provider]=openrouter_model
       elif provider=='openrouter':selected[provider]=next((m for m in eligible if 'liquid' in m.lower() or 'nemotron-3.5-lightning' in m.lower()),eligible[0])
       else:selected[provider]=eligible[0]
    write_json(out/'provider_selection.json',{'selected':selected,'blocked':blocked,'billing_tier_verified_by_api':False,'free_plan_basis':'Existing credential-bound operator confirmations; OpenRouter zero-price catalog enforcement','configured_models':configured,'specialized_prompts':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in providers.SYSTEM.items()}})
    checkpoint=out/'api_observations.jsonl';observations=[json.loads(line) for line in checkpoint.read_text().splitlines()] if checkpoint.exists() else []
    frozen=cases();write_json(out/'api_validated_cases.json',frozen)
    saved={(r['case_id'],r['model']) for r in observations};started=time.monotonic()
    for provider,model in selected.items():
      count=sum(r.get('attempts',0) for r in observations if r['provider']==provider);cooldown=any((r.get('error_category') or '').startswith(('rate_limit','quota','auth')) and time.time()<r.get('cooldown_until',r['created_at']+3600) for r in observations if r['provider']==provider)
      for c in frozen:
       if count>=max_per_provider or time.monotonic()-started>=wall_seconds or cooldown:break
       if (c['id'],model) in saved:continue
       # Every attempt, including a failed request, is persisted before any resume.
       attempts=0
       async def attempt():
        nonlocal attempts,count
        if count>=max_per_provider:raise RuntimeError('Hard provider request cap reached')
        attempts+=1;count+=1
       begin=time.perf_counter();r={**c,'case_id':c['id'],'provider':provider,'model':model,'created_at':time.time(),'answer':'','correct':False,'evaluated':True,'verified':False,'tokens':None,'estimated_cost_usd':None,'status':'failed','error_category':None,'max_output_tokens':max_output_tokens,'system_prompt_sha256':hashlib.sha256(providers.system_prompt(c['purpose']).encode()).hexdigest()}
       try:
        response=await providers.generate(model,c['prompt'],purpose=c['purpose'],max_tokens=max_output_tokens,deadline=time.monotonic()+25,max_retries=0,on_attempt=attempt)
        r['finish_reason']=response.get('finish_reason');r['answer']=response['text'];r['tokens']=response.get('usage',{}).get('totalTokenCount');r['usage']=response.get('usage',{});r['estimated_cost_usd']=response.get('cost');r['status']='completed'
        grade=benchmarks.grade({'prompt':c['prompt'],'expected':c['expected']},{'answer':r['answer'],'status':'completed'});r['correct']=bool(grade['correct']);r['grading']=grade
        # Independent benchmark reference validation is not a claim of runtime model verification.
        r['reference_check_passed']=r['correct']
        if c['purpose']=='document':
         from backend.app import evidence
         label=re.search(r'\[[^\]]+\]',c['prompt']).group(0);text=c['prompt'].split(label,1)[1]
         g=evidence.verify_grounding(r['answer'],[{'citation':label,'text':text}]);r['verification']=g;r['verified']=bool(g['passed'] and r['correct'])
       except Exception as error:
        r['error_category']=getattr(error,'category',type(error).__name__);r['status']='timeout' if 'timeout' in r['error_category'].lower() else 'failed'
        # Never serialize exception text that might include URLs/keys.
        r['error']='Provider request did not complete; see error_category and recorded cooldown'
        r['retry_after_seconds']=getattr(error,'retry_after',None)
        r['cooldown_until']=max(providers.state(model).get('cooldown_until',0),time.time()+(r['retry_after_seconds'] or 3600))
        cooldown=True # No repeated quota/network/auth probes during this collection run.
       r['attempts']=attempts;r['duration_ms']=round((time.perf_counter()-begin)*1000,3)
       with checkpoint.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
       observations.append(r);print(provider,c['id'],r['status'],r['correct'],flush=True)
       if not cooldown:await asyncio.sleep(min_interval)
    summaries={}
    for provider in ('gemini','groq','openrouter'):
     rows=[r for r in observations if r['provider']==provider];n=len(rows)
     summaries[provider]={'recorded_cases':n,'actual_attempts':sum(r['attempts'] for r in rows),'accuracy':sum(r['correct'] for r in rows)/n if n else None,'mean_latency_ms':sum(r['duration_ms'] for r in rows)/n if n else None,'failure_rate':sum(r['status']!='completed' for r in rows)/n if n else None,'timeout_rate':sum(r['status']=='timeout' for r in rows)/n if n else None,'verification_success_rate':sum(r['verified'] for r in rows)/n if n else None,'tokens':sum(r['tokens'] for r in rows) if rows and all(r['tokens'] is not None for r in rows) else None,'estimated_cost_usd':sum(r['estimated_cost_usd'] for r in rows) if rows and all(r['estimated_cost_usd'] is not None for r in rows) else None}
    write_json(out/'api_execution_report.json',{'providers':summaries,'same_planned_inputs':True,'comparison_requires_matched_case_ids':True,'max_attempts_per_provider':max_per_provider,'hidden_retries':0,'source':'real provider HTTP responses/errors only','quota_remaining':'Unknown unless returned by provider; collector caps are additional safety limits','production_activated':False})
    return observations

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--collect',action='store_true');p.add_argument('--confirm-free-accounts',action='store_true',help='Operator confirms current Gemini/Groq accounts are free with billing disabled; process-local credential binding only');p.add_argument('--max-per-provider',type=int,default=12);p.add_argument('--wall-seconds',type=int,default=600);p.add_argument('--interval',type=float,default=7);p.add_argument('--max-output-tokens',type=int,default=384);p.add_argument('--providers',default='gemini,groq,openrouter');p.add_argument('--openrouter-model',default=None);p.add_argument('--merge-jsonl',type=Path,nargs='*',default=[]);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    target_providers=tuple(x.strip() for x in a.providers.split(',') if x.strip())
    rows=asyncio.run(collect(a.output,a.max_per_provider,a.interval,a.wall_seconds,a.confirm_free_accounts,a.max_output_tokens,target_providers,a.openrouter_model)) if a.collect else ([json.loads(l) for l in (a.output/'api_observations.jsonl').read_text().splitlines() if l.strip()] if (a.output/'api_observations.jsonl').exists() else [])
    for extra in a.merge_jsonl:
     rows.extend(json.loads(l) for l in extra.read_text().splitlines() if l.strip())
    rows=audit_observations(rows,a.output)
    print(json.dumps(fit(rows,a.output),indent=2))
if __name__=='__main__':main()
