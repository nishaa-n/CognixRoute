"""Fresh follow-up inputs after the learned-label parse guard; no model retraining."""
from benchmark_colab_experiment import *

async def followup():
 storage.init();token=storage.RECORD_OBSERVATIONS.set(False);await local_provider.refresh()
 numeric=[('Calculate 318+527.',318+527),('Calculate (212-39)*4.',(212-39)*4),('Calculate 6.5% of 1800.',117),('Convert 3.25 kilometers to meters.',3250),('Convert -4 Celsius to Fahrenheit.',24.8),('Calculate the mean of [7, 13, 24, 32].',19),('Calculate the median of [5,9,21,33].',15),('Calculate population variance of [1, 5, 7, 11].',13),('Calculate simple interest on INR 8400 at 3.5% per year for 2 years.',588),('An item costs INR 3600 plus 12% GST. Calculate its total price.',4032),('Calculate 7**5.',16807),('Calculate sqrt(3721).',61)]
 suite=[{'id':f'followup-{i}','prompt':q,'expected':{'type':'numeric','value':v},'category':'numerical'} for i,(q,v) in enumerate(numeric)]
 suite.extend([{'id':'followup-csv','prompt':'Find the total Sales in the attached CSV file.','expected':{'type':'numeric','value':145},'category':'csv','csv':'Product,Sales\nA,38\nB,51\nC,56\n'}, {'id':'followup-doc','prompt':'According to the attached policy, how many days are allowed for expense receipts?','expected':{'type':'numeric','value':32},'category':'document','document':'Birch staff policy: Annual leave is 27 days. Expense receipts must be submitted within 32 days.'},{'id':'followup-code','prompt':'What does Python 3 print for print(bool([]))?','expected':{'type':'text','accept':['false']},'category':'coding'},{'id':'followup-fact','prompt':'In a computer specification, expand the abbreviation RAM.','expected':{'type':'text','accept':['random access memory']},'category':'factual'}])
 known={' '.join(r['question'].casefold().split()) for file in Path('/Users/nisha/Documents/Codex/2026-12-05/g/outputs/CognixRoute_Training_7500').glob('*_dataset.csv') for r in csv.DictReader(file.open())}
 previous=json.loads((OUT/'frozen_unseen_cases.json').read_text());known|={' '.join(c['prompt'].casefold().split()) for c in previous}
 assert all(' '.join(c['prompt'].casefold().split()) not in known for c in suite)
 (OUT/'frozen_followup_cases.json').write_text(json.dumps(suite,indent=2));rows=[]
 for i,c in enumerate(suite):
  for arm in (['experimental','fixed'] if i%2==0 else ['fixed','experimental']):
   r=await execute(c,arm);rows.append(r);(OUT/'followup_execution_observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));print(c['id'],arm,r['status'],r['correct'],flush=True)
 report={'cases':len(suite),'summary':{arm:summary([r for r in rows if r['arm']==arm]) for arm in ('experimental','fixed')},'candidate_weights_retrained':False,'code_change':'Reject classifier-created deterministic tool intents without parser-validated parameters; recovery reverts to existing planner.','independent_scope':'Fresh prompts/operands/reference files; task families overlap development. Original 32-case results are retained, not replaced.','production_activated':False,'provider_mode':'LOCAL_ONLY','same_resource_caps':True}
 (OUT/'followup_e2e_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']),flush=True);storage.RECORD_OBSERVATIONS.reset(token)
if __name__=='__main__':asyncio.run(followup())
