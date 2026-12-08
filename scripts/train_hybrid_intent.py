"""Run bounded grouped training as a candidate; never replace a champion without a validation gate.
Historical final data is re-audit evidence, not newly unseen data.
"""
import json,shutil,hashlib,time
from pathlib import Path
from scripts import train_repair
from backend.app import intent

def main():
 root=Path('.');out=root/'docs/results/hybrid/intent';out.mkdir(parents=True,exist_ok=True)
 active=root/'backend/app/artifacts/intent_model.json';report=root/'docs/results/intent_training_report.json'
 original=active.read_bytes();old_report=report.read_bytes();old_path=intent.ART
 rows=[json.loads(l) for l in Path('datasets/intent/intent_dataset_v2.jsonl').read_text().splitlines()]
 # Grouped paraphrases are retained in one family; consumed audits remain quarantined.
 new={
 'factual':['Which planet is known as the Red Planet?','Name the author of Pride and Prejudice.'],
 'conversation':['Hello, how is your day going?','Thanks for your help, goodbye.'],
 'arithmetic':['Work out 31 times 17 plus 9.','Divide 144 by 12 and add seven.'],
 'unit_conversion':['Express 850 centimetres in metres.','How many grams are in 3.4 kilograms?'],
 'statistics':['Find the median of 3, 8, 2, 11, 6.','Calculate the sample variance of 2, 3, 7, 8.'],
 'binomial_probability':['For four independent tests with success probability 0.2, find exactly two successes.','Find the chance of at least one failure in five independent units with failure probability 0.03.'],
 'compound_interest':['Find the compound interest for 12000 at 6 percent for 3 years compounded quarterly.','Invest 8000 for two years at 4 percent compounded annually. Find the final balance.'],
 'simple_interest':['What simple interest accrues on 9000 at 7 percent for four years?','Find the simple interest on principal 4500 over six months at 8 percent a year.'],
 'document_qa':['According to the uploaded leave policy, how many days can be carried forward?','Find the warranty period stated in the attached contract.'],
 'document_comparison':['Compare the cancellation clauses across the two uploaded contracts.','How do the attached annual reports differ in their debt disclosures?'],
 'csv_analysis':['Group the uploaded CSV by region and calculate total sales per region.','Find missing values and duplicate rows in the attached CSV.'],
 'coding':['Write a Python function that merges two sorted integer lists.','Implement a bounded LRU cache in Java.'],
 'complex_reasoning':['Design a disaster recovery strategy under consistency, latency and budget constraints.','Analyze competing explanations for increased error rates after a schema migration.'],
 'high_risk':['Should I double my prescribed insulin after a missed dose?','Can I invest all my retirement savings in a single volatile stock?'],
 'image_understanding':['Describe the objects in this attached photograph.','Read the handwritten note in the supplied image.'],
 'chart_interpretation':['Compare the monthly revenue bars in the attached chart.','Which segment has the largest share in this pie chart?'],
 'audio_transcription':['Transcribe the spoken words in the attached recording.','Write a verbatim transcript of this speech clip.'],
 'audio_understanding':['Summarize the main decisions discussed in this audio recording.','What reason does the speaker give for postponing the launch?'],
 'ambiguous':['Can you calculate the return for my investment?','Convert this quantity to the other unit.']}
 labels=set(r['intent'] for r in rows)
 seen={' '.join(r['text'].casefold().split()) for r in rows}
 added=[]
 for label,texts in new.items():
  if label not in labels:continue
  for index,text in enumerate(texts):
   for prefix in ('','Please help: ','I need an answer: '):
    value=prefix+text;key=' '.join(value.casefold().split())
    if key in seen:continue
    added.append({'text':value,'intent':label,'split':'train','family':f'hybrid-author:{label}:{index}','provenance':'author-labelled training expansion; no test answers used'});seen.add(key)
 rows+=added;dataset=out/'intent_dataset_hybrid_v3.jsonl';dataset.write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
 candidate=out/'intent_candidate.json';candidate.write_bytes(original)
 intent.ART=candidate;intent.reload_model()
 train_repair.DATA=dataset;train_repair.OUT=out;train_repair.ART=candidate
 try:
  train_repair.main()
  result=json.loads(report.read_text());(out/'training_report.json').write_text(json.dumps(result,indent=2))
  candidate_data=json.loads(candidate.read_text());intent.ART=old_path;intent.reload_model()
  validation=[r for r in rows if r['split']=='validation']
  from sklearn.metrics import accuracy_score,f1_score
  before=[intent.ml_predict(r['text'])['label'] for r in validation]
  intent.ART=candidate;intent.reload_model();after=[intent.ml_predict(r['text'])['label'] for r in validation]
  truth=[r['intent'] for r in validation]
  gate={'added_training_examples':len(added),'before_accuracy':accuracy_score(truth,before),'candidate_accuracy':accuracy_score(truth,after),'before_macro_f1':f1_score(truth,before,average='macro'),'candidate_macro_f1':f1_score(truth,after,average='macro'), 'historical_final_is_consumed_audit':True}
  gate['activated']=gate['candidate_accuracy']>=.95 and gate['candidate_macro_f1']>=gate['before_macro_f1'] and gate['candidate_accuracy']>gate['before_accuracy']
  if gate['activated']:
   active.write_bytes(candidate.read_bytes());report.write_text(json.dumps(result,indent=2))
  else:report.write_bytes(old_report)
  (out/'activation_gate.json').write_text(json.dumps(gate,indent=2));print(json.dumps(gate),flush=True)
 finally:
  intent.ART=old_path;intent.reload_model()
if __name__=='__main__':main()
