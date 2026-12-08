"""Resumable genuine local observations, independent numeric references, split before execution.
Training data is synthetic authored computation, not a representative user benchmark.
"""
import os,sys,json,time,asyncio,hashlib,math,uuid
from pathlib import Path
from backend.app import providers,storage,local_provider,intent,learning,answer_calibration
from backend.app.execution import Execution
from backend.app.schemas import Request,Budget

def cases():
 rows=[]
 # Parameter groups never cross partitions. Final test cases are never used by fitting/calibration.
 for index in range(60):
  split='train' if index<36 else 'validation' if index<48 else 'test'
  a=13+index*7;b=3+index%9
  operation=index%6
  question,expected=[(f'Calculate {a} * {b}.',a*b),(f'Calculate {a} + {b} * 3.',a+b*3),(f'What is {b}% of {a*100}?',a*b),(f'Convert {a} km to m.',a*1000),(f'Calculate the mean of {a}, {a+2}, {a+4}.',a+2),(f'Calculate simple interest on {a*100} at {b}% for 2 years.',a*b*2)][operation]
  rows.append({'id':f'hybrid-num-{index}','prompt':question,'expected':expected,'split':split,'family':f'parameter-group-{index}'})
 return rows


def grade(answer,expected,question=""):
 from backend.app.benchmarks import numeric_response_text,_numbers
 import re
 selected=numeric_response_text(answer,question)
 # A final equality or explicit result takes precedence over repeated operands.
 values=re.findall(r'(?:=|\bis\b)\s*[₹$]?\s*([-+]?\d+(?:\.\d+)?)',selected.replace(',',''),re.I)
 values=values or _numbers(selected)[:1]
 return bool(values) and math.isclose(float(values[-1]),expected,rel_tol=1e-8,abs_tol=.01)


async def collect():
 storage.init();providers.PROVIDER_MODE.set('LOCAL_ONLY');await local_provider.refresh()
 directory=storage.DATA/'router-training/live';directory.mkdir(parents=True,exist_ok=True)
 path=directory/'hybrid_checkpoint.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else [];done={(r['case_id'],r['collection_arm']) for r in rows}
 dataset=cases();(directory/'hybrid_cases.json').write_text(json.dumps(dataset,indent=2))
 # Warm-model reuse, one model at a time. All observations including failures are kept.
 for arm in ['adaptive_local','light_local','medium_local']:
  for case in dataset:
   if (case['id'],arm) in done:continue
   baseline=False if arm=='adaptive_local' else 'fixed_light' if arm=='light_local' else 'fixed_medium'
   req=Request(prompt=case['prompt'],mode='live',provider_mode='LOCAL_ONLY',baseline=baseline,threshold=.95,budget=Budget(seconds=35,model_calls=1,escalations=0,output_tokens=192))
   execution=Execution(req);token=storage.RECORD_OBSERVATIONS.set(False)
   try:await execution.run()
   finally:storage.RECORD_OBSERVATIONS.reset(token)
   trace=execution.trace;a=trace.get('analysis') or {};plan=(trace.get('plans') or [{}])[0];conf=trace.get('confidence') or {}
   family=plan.get('family','unavailable');correct=int(grade(trace.get('answer',''),case['expected'],case['prompt'])) if trace.get('answer') else 0
   row={'case_id':case['id'],'split':case['split'],'family':case['family'],'prompt':case['prompt'],'expected':case['expected'],'collection_arm':arm,
        'route':plan.get('id','unavailable'),'route_family':family,'intent_group':a.get('group','unknown'),'intent':a.get('intent','unknown'),'complexity':a.get('score',0),
        'correct':correct,'independent_grade':'explicit final / first result numeric comparison to separately computed reference','answer':trace.get('answer'),
        'outcome':'correct' if correct else 'incorrect','status':trace['status'],'latency_ms':trace['duration_ms'],'tokens':trace['tokens'],'model_calls':trace['provider_attempts'],'tool_calls':trace['tool_calls'],'cost':trace['cost'],
        'confidence':conf.get('score'),'confidence_features':conf.get('features',answer_calibration.features(a,'unverified',quality=plan.get('expected_quality',0))),
        'provider_mode':'LOCAL_ONLY','trace_id':trace['id'],'models':[n.get('model') for n in plan.get('nodes',[]) if n.get('model')],'escalations':trace['escalations'],'termination':trace.get('termination'),'source':'real local inference / deterministic tools'}
   with path.open('a') as file:file.write(json.dumps(row)+'\n')
   rows.append(row);print(len(rows),case['id'],arm,trace['status'],correct,flush=True)
 result={'purpose':'route_collection','mode':'live','provider_mode':'LOCAL_ONLY','dataset_version':'hybrid-computation-v1','rows':rows,'created':time.time(),'note':'Actual local model and tool executions; generated supported numeric tasks, not representative broad-user accuracy'}
 # This collection is isolated from prior provider observations, which are backed up and retained.
 target=directory/'collection_v3.json'
 if target.exists() and not (directory/'collection_before_hybrid.json').exists():(directory/'collection_before_hybrid.json').write_bytes(target.read_bytes())
 target.write_text(json.dumps(result,indent=2));storage.set_config('collection:live',{'rows':len(rows),'created':time.time(),'dataset_version':result['dataset_version']})
 return result

if __name__=='__main__':asyncio.run(collect())
