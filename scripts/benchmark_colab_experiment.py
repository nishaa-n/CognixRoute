"""Fresh paired end-to-end experiment. Isolated DB; no test observations train production."""
import os,sys,tempfile,json,asyncio,time,hashlib,statistics,csv,argparse,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.configuration import load_environment
load_environment();os.environ['NEUROROUTE_DATA']=tempfile.mkdtemp(prefix='cognix-colab-e2e-')
from backend.app import storage,providers,local_provider,benchmarks,experimental_routing as experiment
from backend.app.schemas import Request,Budget
from backend.app.execution import Execution
from decimal import Decimal as D
OUT=Path(os.environ.get('COGNIX_EXPERIMENT_OUTPUT',str(ROOT/'docs/results/colab_experiment')));OUT.mkdir(parents=True,exist_ok=True)

def cases():
 numeric=[('Add 197 and 286.',197+286),('Calculate 7.5 percent of 2700.',D('7.5')*2700/100),('Compute (144+37)*6.',(144+37)*6),('Calculate 3**7.',3**7),('Calculate 940/8.',940/8),('Calculate 5/7 + 3/14.',13/14),('Calculate sqrt(2401).',49),('Calculate sin(pi/6).',.5),('Calculate factorial(7).',math.factorial(7)),('Solve 3*x+17=101.',28),('Calculate simple interest on INR 7200 at 4.5% per year for 3.5 years.',D(7200)*D('.045')*D('3.5')),('Calculate compound interest on INR 13200 at 6% per year for 3 years compounded annually.',D(13200)*(D('1.06')**3-1)),('An item costs INR 1250. Calculate the final price after an 18% discount.',1250*.82),('Calculate the total price of INR 2400 plus 18% GST.',2400*1.18),('Bought for INR 200 and sold for INR 250. Calculate profit percentage.',25),('Convert 1.75 kilometers to meters.',1750),('Convert 2.4 meters to centimeters.',240),('Convert 14 Fahrenheit to Celsius.',-10),('Convert 0.75 square meters to square centimeters.',7500),('Convert 2.5 miles to kilometers.',2.5*1.609344),('Calculate the mean of [9,13,22,40].',21),('Calculate the median of [2,8,15,37].',11.5),('Calculate population variance of [2,4,8,10].',10),('Calculate population standard deviation of [4,4,4].',0),('Four independent servers each fail with probability 0.2. Calculate the probability of at least two failures.',.1808),('Convert 135 minutes to seconds.',8100),('Calculate the greatest common divisor of 84 and 126.',42)]
 result=[{'id':f'fresh-{i+1:02}','prompt':q,'expected':{'type':'numeric','value':float(v),'tolerance':1e-5},'category':'deterministic'} for i,(q,v) in enumerate(numeric)]
 result.extend([{'id':'fresh-csv','prompt':'What is the total Sales in the attached CSV?','expected':{'type':'numeric','value':86},'category':'csv','csv':'Order,Sales\nA,17\nB,29\nC,40\n'}, {'id':'fresh-doc','prompt':'According to the attached handbook, how many annual paid leave days are provided?','expected':{'type':'numeric','value':23},'category':'document','document':'Willow employee handbook: Annual paid leave is 23 days. Expense receipts are due within 19 days.'},{'id':'fresh-fifo','prompt':'What does FIFO stand for in computing?','expected':{'type':'text','accept':['first in first out','first-in-first-out','first in, first out']},'category':'factual'},{'id':'fresh-code','prompt':"In Python 3, what does print(len({'red':2,'blue':5})) output?",'expected':{'type':'numeric','value':2},'category':'coding'},{'id':'fresh-logic','prompt':'All Zets are Jars. Item R is a Zet. Is Item R a Jar? Answer yes or no.','expected':{'type':'text','accept':['yes'],'reject':['no']},'category':'reasoning'}])
 return result

def summary(rows):
 n=len(rows);lat=[r['duration_ms'] for r in rows];cost=[r['estimated_cost_usd'] for r in rows]
 return {'attempted':n,'answer_accuracy':sum(r['correct'] for r in rows)/n if n else None,'mean_latency_ms':statistics.mean(lat) if lat else None,'median_latency_ms':statistics.median(lat) if lat else None,'tokens':sum(r['tokens'] for r in rows),'model_calls':sum(r['model_calls'] for r in rows),'tool_calls':sum(r['tool_calls'] for r in rows),'estimated_cost_usd':sum(cost) if all(v is not None for v in cost) else None,'cost_complete':all(v is not None for v in cost),'failure_rate':sum(r['status'] not in ('completed','uncertain') for r in rows)/n if n else None,'timeout_rate':sum(r['timeout'] for r in rows)/n if n else None,'verification_success_rate':sum(r['verified'] for r in rows)/n if n else None}

async def execute(case,arm,provider_mode='LOCAL_ONLY'):
 docs=[];atts=[]
 if case.get('document'):docs=[storage.ingest(case['id']+'.txt',[(1,case['document'])])]
 if case.get('csv'):
  import uuid
  aid=uuid.uuid4().hex
  with storage.db() as db:db.execute("INSERT INTO attachments(id,name,mime,payload,created,owner_id) VALUES(?,?,?,?,datetime('now'),?)",(aid,case['id']+'.csv','text/csv',case['csv'].encode(),'__local__'))
  atts=[aid]
 request=Request(prompt=case['prompt'],routing_mode='experimental' if arm=='experimental' else 'production',baseline='fixed_light' if arm=='fixed' else False,document_ids=docs,attachment_ids=atts,mode='live',provider_mode=provider_mode,threshold=.8,budget=Budget(model_calls=1,tool_calls=12,escalations=0,seconds=12,output_tokens=192,max_cost=0))
 e=Execution(request);await e.run();t=e.trace;g=benchmarks.grade(case,t);error=t.get('error') or {};termination=t.get('termination') or ''
 r={'case_id':case['id'],'arm':arm,'prompt':case['prompt'],'expected':case['expected'],'answer':t['answer'],'correct':g['correct'],'grading':g['method'],'status':t['status'],'duration_ms':t['duration_ms'],'tokens':t['tokens'],'model_calls':t['provider_attempts'],'tool_calls':t['tool_calls'],'estimated_cost_usd':t['cost'],'verified':bool((t.get('confidence') or {}).get('verified')),'timeout':'timeout' in (error.get('category','')+' '+termination).lower() or 'deadline' in termination.lower(),'route':t['plans'][-1]['id'] if t['plans'] else None,'models_used':t['models_used'],'experimental':(t.get('analysis') or {}).get('experimental'),'analysis':t.get('analysis'),'answer_confidence':t.get('confidence'),'termination':termination}
 return r

async def main():
 storage.init();token=storage.RECORD_OBSERVATIONS.set(False);await local_provider.refresh()
 source=Path(os.environ.get('COGNIX_DATASET','/Users/nisha/Documents/Codex/2026-12-05/g/outputs/CognixRoute_Training_7500'))
 known={' '.join(r['question'].casefold().split()) for file in source.glob('*_dataset.csv') for r in csv.DictReader(file.open())}
 suite=cases();assert all(' '.join(c['prompt'].casefold().split()) not in known for c in suite)
 (OUT/'frozen_unseen_cases.json').write_text(json.dumps(suite,indent=2));checkpoint=OUT/'execution_observations.jsonl';rows=[json.loads(line) for line in checkpoint.read_text().splitlines()] if checkpoint.exists() else [];completed={(r['case_id'],r['arm']) for r in rows}
 for i,case in enumerate(suite):
  for arm in (['experimental','fixed'] if i%2==0 else ['fixed','experimental']):
   if (case['id'],arm) in completed:continue
   row=await execute(case,arm);rows.append(row)
   (OUT/'execution_observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));print(case['id'],arm,row['status'],row['correct'],round(row['duration_ms']),'ms',flush=True)
 # Distinct calibration-training/validation inputs. No benchmark/test row is fitted or activated.
 calibration=[]
 for split,offset in [('train',0),('validation',100)]:
  for i in range(8):
   a=903+offset+i*19;b=217+i*13;case={'id':f'calibration-{split}-{i}','prompt':f'Calculate {a}+{b}.','expected':{'type':'numeric','value':a+b},'category':'deterministic'}
   row=await execute(case,'experimental');row['split']=split;calibration.append(row)
 (OUT/'separate_calibration_observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in calibration))
 calibrated={'status':'Blocked: insufficient independent train/validation outcomes and/or both correctness classes','observations':len(calibration),'training':sum(r['split']=='train' for r in calibration),'validation':sum(r['split']=='validation' for r in calibration),'correctness_classes':sorted(set(r['correct'] for r in calibration)),'minimum_training':50,'minimum_validation':15,'active':False,'production_calibration_changed':False,'benchmark_test_rows_used_for_training':0}
 (OUT/'answer_calibration_candidate_status.json').write_text(json.dumps(calibrated,indent=2))
 report={'suite_sha256':hashlib.sha256((OUT/'frozen_unseen_cases.json').read_bytes()).hexdigest(),'cases':len(suite),'exact_overlap_with_supervised_dataset':0,'independent_scope':'New question strings and values, not a representative real-user or new-family trial; no test feedback used to retrain candidates.','provider_mode':'LOCAL_ONLY','baseline':'fixed_light; one configured local light model with the same references and resource caps','budget':{'seconds_per_arm':12,'model_calls_per_arm':1,'tool_calls_per_arm':12,'output_tokens':192,'max_external_api_cost_usd':0},'order':'Alternating adaptive/fixed order per case','summary':{arm:summary([r for r in rows if r['arm']==arm]) for arm in ['experimental','fixed']},'answer_calibration':calibrated,'production_policy_activated':False,'source_dataset_review_pending':4050,'note':'Accuracy is deterministic/reference-rubric grading, not confidence. Uncertain answers can match ground truth but are not independently verified. Cost is estimated provider pricing; local external API cost is zero, not electricity/hardware cost.'}
 (OUT/'independent_e2e_report.json').write_text(json.dumps(report,indent=2));storage.RECORD_OBSERVATIONS.reset(token);print(json.dumps(report['summary']),flush=True)

if __name__=='__main__':asyncio.run(main())
