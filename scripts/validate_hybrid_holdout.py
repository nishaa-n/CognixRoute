"""Correct the numeric-template split and evaluate a pre-frozen genuinely new task-family holdout.
All original outcomes remain in the development audit; no failed observation is deleted.
"""
import asyncio,json,math,statistics,time,hashlib
from decimal import Decimal
from pathlib import Path
from backend.app import providers,storage,local_provider
from backend.app.schemas import Request,Budget
from backend.app.execution import Execution
from scripts.collect_hybrid import grade

async def run():
 storage.init();providers.PROVIDER_MODE.set('LOCAL_ONLY');await local_provider.refresh();directory=storage.DATA/'router-training/live';path=directory/'collection_v3.json';collection=json.loads(path.read_text())
 original=directory/'collection_protocol_v1_audit.json'
 if not original.exists():original.write_bytes(path.read_bytes())
 rows=json.loads(original.read_text())['rows']
 for row in rows:
  operation=int(row['case_id'].split('-')[-1])%6
  row['previous_split']=row['split'];row['split']='train' if operation in (0,1,2) else 'validation' if operation==3 else 'audit'
  row['family']='template-operation-'+str(operation)
 # These questions and references are frozen before requesting any generated answer.
 fresh=[]
 for i,n in enumerate((196,225,289,361)):
  fresh.append({'id':f'fresh-root-{i}','family':'unseen-square-root','prompt':f'Calculate the square root of {n}.','expected':math.sqrt(n)})
 for i,values in enumerate(([3,19,8,11,2],[27,4,16,12,9],[31,22,6,15,8],[24,1,18,7,13])):
  fresh.append({'id':f'fresh-median-{i}','family':'unseen-median','prompt':'Calculate the median of '+', '.join(map(str,values))+'.','expected':statistics.median(values)})
 for i,p in enumerate((10000,15000,20000,25000)):
  value=Decimal(p)*(Decimal('1.05')**2-1)
  fresh.append({'id':f'fresh-compound-{i}','family':'unseen-compound-interest','prompt':f'Calculate compound interest on {p} at 5% for two years compounded annually.','expected':float(value)})
 manifest=directory/'fresh_holdout_frozen.json';raw=json.dumps(fresh,indent=2)
 if manifest.exists():assert manifest.read_text()==raw,'Frozen holdout must not change'
 else:manifest.write_text(raw)
 checkpoint=directory/'fresh_holdout_results.jsonl';new=[json.loads(line) for line in checkpoint.read_text().splitlines()] if checkpoint.exists() else [];done={(r['case_id'],r['collection_arm']) for r in new}
 for arm,baseline in [('adaptive_local',False),('light_local','fixed_light')]:
  for case in fresh:
   if (case['id'],arm) in done:continue
   execution=Execution(Request(prompt=case['prompt'],provider_mode='LOCAL_ONLY',baseline=baseline,threshold=.95,budget=Budget(model_calls=1,escalations=0,seconds=60,output_tokens=1024)))
   token=storage.RECORD_OBSERVATIONS.set(False)
   try:await execution.run()
   finally:storage.RECORD_OBSERVATIONS.reset(token)
   t=execution.trace;a=t.get('analysis') or {};p=(t.get('plans') or [{}])[0];conf=t.get('confidence') or {}
   row={'case_id':case['id'],'family':case['family'],'split':'test','collection_arm':arm,'prompt':case['prompt'],'expected':case['expected'],'answer':t.get('answer'),
        'correct':int(grade(t.get('answer') or '',case['expected'],case['prompt'])),'status':t['status'],'intent_group':a.get('group','unknown'),'intent':a.get('intent','unknown'),'complexity':a.get('score',0),'route':p.get('id','unavailable'),'route_family':p.get('family','unavailable'),
        'latency_ms':t['duration_ms'],'tokens':t['tokens'],'model_calls':t['provider_attempts'],'tool_calls':t['tool_calls'],'cost':t['cost'],'confidence':conf.get('score'),'confidence_features':conf.get('features',[0]*9),'trace_id':t['id'],'provider_mode':'LOCAL_ONLY','source':'actual fresh local inference; frozen new task families'}
   new.append(row)
   with checkpoint.open('a') as output:output.write(json.dumps(row)+'\n')
   print(len(new),case['id'],arm,row['correct'],t['status'],flush=True)
 collection.update(rows=rows+new,dataset_version='hybrid-family-disjoint-v2',protocol='Train: multiply/add/percentage. Validation: length conversion. Old mean/simple-interest observations are retained as consumed audit only. Final: new square-root/median/compound-interest families frozen before execution.',final_sha256=hashlib.sha256(raw.encode()).hexdigest())
 groups={split:{r['family'] for r in collection['rows'] if r['split']==split} for split in ('train','validation','test')}
 assert not(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test'])
 path.write_text(json.dumps(collection,indent=2))
if __name__=='__main__':asyncio.run(run())
