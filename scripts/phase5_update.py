"""Small, resumable genuine observation collection; no benchmark cases train the policy."""
import asyncio,json,time,hashlib
from pathlib import Path
from backend.app import storage,providers,local_provider,learning,benchmarks,intent,routing
from backend.app.execution import Execution
from backend.app.schemas import Request,Budget
ROOT=Path(__file__).resolve().parents[1]

def cases():
 result=[]
 for i,(q,a) in enumerate([('Calculate 43 * 7.',301),('Calculate 29 + 64.',93),('What is 13% of 700?',91),('Calculate 57 * 8.',456),('Calculate 81 + 46.',127),('What is 17% of 900?',153)]):result.append({'id':f'learn-train-{i}','split':'train','prompt':q,'expected':{'type':'numeric','value':a},'arms':['local','fixed_light']})
 for i,(q,a) in enumerate([('Convert 2.7 km to metres.',2700),('Convert 4.3 kg to grams.',4300),('Convert 6.5 hours to minutes.',390)]):result.append({'id':f'learn-val-{i}','split':'validation','prompt':q,'expected':{'type':'numeric','value':a},'arms':['local','fixed_light']})
 for i,(q,a) in enumerate([('Calculate the median of 11, 17, 29.',17),('Calculate the mean of 21, 27, 33.',27),('Calculate the median of 32, 41, 58.',41)]):result.append({'id':f'learn-test-{i}','split':'test','prompt':q,'expected':{'type':'numeric','value':a},'arms':['local','fixed_light']})
 for split,items in [('train',[('Italy','Rome'),('Spain','Madrid'),('Portugal','Lisbon'),('Canada','Ottawa'),('Egypt','Cairo'),('Kenya','Nairobi')]),('validation',[('Earth\'s natural satellite','Moon'),('the element with symbol He','helium'),('the SI unit of force','newton')]),('test',[('the full form of CPU','central processing unit'),('the meaning of HTTP status 404','not found'),('the full form of FIFO','first in first out')])]:
  for i,(subject,answer) in enumerate(items):
   q=f'What is the capital of {subject}? Answer briefly.' if split=='train' else f'What is {subject}? Answer briefly.'
   result.append({'id':f'learn-fact-{split}-{i}','split':split,'prompt':q,'expected':{'type':'text','accept':([answer,'cannot find the requested resource','cannot find requested resource'] if answer=='not found' else [answer])},'arms':['light']})
 return result

async def main():
 storage.init();await local_provider.refresh();directory=storage.DATA/'router-training/live';directory.mkdir(parents=True,exist_ok=True)
 dataset=cases();signature=hashlib.sha256(json.dumps(dataset,sort_keys=True).encode()).hexdigest()
 forbidden={' '.join(c['prompt'].casefold().split()) for c in benchmarks.load('phase4_smoke30')['cases']}
 assert not forbidden & {' '.join(c['prompt'].casefold().split()) for c in dataset}
 frozen=directory/'phase5-frozen-cases.json'
 if frozen.exists() and json.loads(frozen.read_text())!=dataset:raise ValueError('Frozen collection changed')
 frozen.write_text(json.dumps(dataset,indent=2));checkpoint=directory/'phase5-checkpoint.json'
 rows=json.loads(checkpoint.read_text()) if checkpoint.exists() else [];done={(r['case_id'],r['collection_arm']) for r in rows}
 token=storage.RECORD_OBSERVATIONS.set(False)
 try:
  for case in dataset:
   for arm in case['arms']:
    if (case['id'],arm) in done:continue
    request=Request(prompt=case['prompt'],provider_mode='HYBRID_FREE',candidate='llm:light' if arm=='light' else None,baseline='fixed_light' if arm=='fixed_light' else False,budget=Budget(seconds=20,model_calls=1 if arm!='local' else 0,escalations=0,output_tokens=256))
    e=Execution(request);await e.run();t=e.trace;g=benchmarks.grade(case,t);a=t['analysis'];p=(t['plans'] or [{}])[-1]
    row={'case_id':case['id'],'split':case['split'],'collection_arm':arm,'prompt':case['prompt'],'expected':case['expected'],'answer':t['answer'],'trace_id':t['id'],'intent':a['intent'],'intent_group':a['group'],'complexity':a['score'],'route':p.get('id','unavailable'),'route_family':p.get('family','unavailable'),'correct':int(g['correct']),'outcome':'success' if g['correct'] else ('provider_failure' if (t.get('error') or {}).get('category','').startswith('provider_') else 'incorrect'),'latency_ms':t['duration_ms'],'model_calls':t['provider_attempts'],'tool_calls':t['tool_calls'],'tokens':t['tokens'],'cost':t['cost'],'models':t['models_used'],'confidence':(t.get('confidence') or {}).get('score'),'status':t['status'],'failure_category':(t.get('error') or {}).get('category')}
    rows.append(row);checkpoint.write_text(json.dumps(rows,indent=2));print('learning',len(rows),'/36',case['split'],arm,bool(g['correct']),flush=True)
 finally:storage.RECORD_OBSERVATIONS.reset(token)
 collection={'mode':'live','provider_mode':'HYBRID_FREE','dataset_version':'phase5-independent-v1','case_signature':signature,'rows':rows,'created':time.time(),'purpose':'route_collection','note':'Separate numerical operation families and factual domains; benchmark questions excluded. Every outcome retained.'}
 path=directory/'collection_v3.json'
 if path.exists() and not (directory/'collection-before-phase5.json').exists():(directory/'collection-before-phase5.json').write_bytes(path.read_bytes())
 path.write_text(json.dumps(collection,indent=2));policy=learning.fit('live');evaluation=learning.evaluate('live');activated=False
 try:policy=learning.activate('live');activated=True
 except ValueError as error:policy['activation_limitation']=str(error)
 proof_req=Request(prompt='Calculate 47 * 23.',provider_mode='HYBRID_FREE',budget=Budget(model_calls=0));proof=Execution(proof_req);await proof.run()
 report={'collection_signature':signature,'samples':{split:sum(r['split']==split for r in rows) for split in ['train','validation','test']},'policy':policy,'heldout':evaluation,'activated':activated,'runtime_proof':proof.trace,'limitation':'Small numerical/simple-factual sample. Counterfactual comparisons use only executed route options; no universal learned-routing accuracy claim.'}
 out=ROOT/'docs/results/phases3-6';out.mkdir(exist_ok=True);(out/'learning.json').write_text(json.dumps(report,indent=2));(out/'training-observations.json').write_text(json.dumps(collection,indent=2));(out/'frozen-learning-cases.json').write_text(json.dumps(dataset,indent=2))
 if activated:(ROOT/'backend/app/artifacts/hybrid_routing_policy.json').write_text(json.dumps(policy,indent=2))
 await local_provider.close()
 if providers.client:await providers.client.aclose()
 print('LEARNING',activated,evaluation,flush=True)

if __name__=='__main__':asyncio.run(main())
