"""Task-specific difficulty labels; the same domain contains three complexity levels.
Grouped templates prevent numeric variants entering different splits. Curated labels are not universal reasoning truth.
"""
import json,time,hashlib
from pathlib import Path
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold,cross_val_score
from sklearn.metrics import classification_report,f1_score,confusion_matrix
from scripts.train_intent import vectorizers
TASKS={
'simple':[
('arithmetic','Multiply {a} by {b}.'),('finance','Find simple interest on {a} at {b}% for one year.'),('coding','Write a function that adds two integers.'),('document','Find the stated renewal date in one paragraph.'),('statistics','Find the mean of {a}, {b}, and 10.'),('reasoning','Explain what a queue is in one sentence.'),('units','Convert {a} kilometres into metres.'),('algebra','Solve x + {a} = {b}.'),('science','Calculate force when mass is {a} kg and acceleration is {b} m/s squared.')],
'moderate':[
('arithmetic','Compute the discounted subtotal for {a} items at {b} each, add 12 percent tax, and divide the total between three people.'),('finance','Compare quarterly and annual compounding on principal {a} at {b}% for five years and explain the difference.'),('coding','Implement a parser with validation and tests for malformed CSV rows.'),('document','Combine the warranty and cancellation clauses from two supplied documents and cite each.'),('statistics','Compute sample variance and standard deviation for {a}, {b}, 12, 15 and explain the difference from population variance.'),('reasoning','Compare two caching strategies and explain their trade-offs under a stated workload.'),('units','Convert {a} litres per minute to cubic metres per second and calculate the volume after {b} minutes.'),('algebra','Solve two simultaneous linear equations and substitute both values to check the solution.'),('science','Calculate travel time with acceleration then constant speed, checking dimensions at both stages.')],
'complex':[
('arithmetic','Optimize an integer allocation across {a} warehouses with capacity, shipping and fairness constraints; prove feasibility and compare alternative solutions.'),('finance','Model correlated credit losses under three macroeconomic scenarios, quantify sensitivity, justify assumptions and evaluate robustness of a hedging strategy.'),('coding','Design a distributed consensus implementation, reason about Byzantine failure and concurrency, prove key invariants and propose adversarial tests.'),('document','Reconcile conflicting definitions across six long contracts, trace clause dependencies, identify exceptions and explain unresolved ambiguities with citations.'),('statistics','Choose a causal identification strategy for observational time series with confounding and missingness; derive uncertainty and assess sensitivity to assumptions.'),('reasoning','Diagnose interacting failures across a distributed system from incomplete contradictory logs, compare causal hypotheses and design discriminating experiments.'),('units','Design and verify a dimensionally consistent coupled fluid and thermal simulation with nonlinear feedback, stability analysis and bounded numerical error.'),('algebra','Analyze a parameter-dependent nonlinear system, determine bifurcation conditions and prove stability in each regime.'),('science','Derive and solve coupled differential equations for a damped driven system, analyze resonance and validate conservation and limiting cases.')]
}
def main():
 out=Path('docs/results/hybrid/complexity');out.mkdir(parents=True,exist_ok=True)
 rows=[]
 for label,templates in TASKS.items():
  for i,(domain,template) in enumerate(templates):
   split='train' if i<5 else 'validation' if i<7 else 'test'
   for j in range(5):rows.append({'text':template.format(a=15+j*7,b=3+j),'label':label,'domain':domain,'group':f'{label}:{domain}','split':split})
 (out/'dataset.json').write_text(json.dumps(rows,indent=2))
 train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation'];test=[r for r in rows if r['split']=='test'];x=[r['text'] for r in train];y=[r['label'] for r in train]
 trials=[];best=None
 for C in (.25,1,4):
  model=Pipeline([('features',FeatureUnion(vectorizers())),('model',LogisticRegression(C=C,class_weight='balanced',max_iter=2000))]);cv=StratifiedGroupKFold(3,shuffle=True,random_state=891)
  scores=cross_val_score(model,x,y,groups=[r['group'] for r in train],cv=cv,scoring='f1_macro');trials.append({'C':C,'fold_macro_f1':scores.tolist(),'mean':float(scores.mean())})
  if best is None or scores.mean()>best[0]:best=(scores.mean(),model)
 m=best[1].fit(x,y);vp=m.predict([r['text'] for r in val]);tp=m.predict([r['text'] for r in test]);vf=f1_score([r['label'] for r in val],vp,average='macro')
 features=m['features'];word,char=features.transformer_list[0][1],features.transformer_list[1][1];clf=m['model']
 active=bool(vf>=.90 and best[0]>=.90)
 artifact={'active':active,'model_version':'complexity-task-difficulty-v2','labels':clf.classes_.tolist(),'coef':clf.coef_.tolist(),'intercept':clf.intercept_.tolist(),'word':{'vocab':{k:int(v) for k,v in word.vocabulary_.items()},'idf':word.idf_.tolist()},'char':{'vocab':{k:int(v) for k,v in char.vocabulary_.items()},'idf':char.idf_.tolist()}}
 (out/'candidate.json').write_text(json.dumps(artifact));report={'active':active,'training_samples':len(train),'validation_samples':len(val),'test_samples':len(test),'grouped_cv_trials':trials,'validation_macro_f1':vf,'test':classification_report([r['label'] for r in test],tp,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix([r['label'] for r in test],tp,labels=clf.classes_).tolist(),'limitations':'Small authored task-difficulty dataset with lexical/domain shift. Numeric variants share one group and are not independent examples. Not a universal complexity benchmark. Never labels exclusively by intent.'}
 if active:Path('backend/app/artifacts/complexity_model.json').write_text(json.dumps(artifact))
 (out/'training_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
