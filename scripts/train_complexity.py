"""Train a coarse complexity estimator from author-reviewed task-family labels.
This is a limited reference taxonomy, not measured reasoning effort or latency.
"""
import json,hashlib,time
from pathlib import Path
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold,cross_validate
from sklearn.metrics import classification_report,confusion_matrix,log_loss
from scripts.train_intent import vectorizers
# Labels apply to the bounded tasks in the curated corpus. Unknown attachment
# length/content is not guessed; the executor still enforces structural bounds.
LEVELS={
'simple':['factual','conversation','translation','arithmetic','scientific','percentage','unit_conversion'],
'moderate':['explanation','summarization','coding','algebra','simple_interest','compound_interest','financial_other','statistics','document_qa','document_summary','document_calculation','image_understanding','chart_interpretation','audio_transcription','audio_understanding','multi_step_reasoning','ambiguous','unsupported_current'],
'complex':['complex_reasoning','high_risk','document_comparison','csv_analysis']}
MAP={k:level for level,ks in LEVELS.items() for k in ks}
def main():
 rows=[json.loads(l) for l in Path('datasets/intent/intent_dataset_v2.jsonl').read_text().splitlines()]
 # Only new curated families were individually reviewed for this taxonomy.
 tr=[r for r in rows if r['split']=='train' and r['family'].startswith('curated:')];te=[r for r in rows if r['split']=='final']
 def y(rr):return [MAP[r['intent']] for r in rr]
 x=[r['text'] for r in tr];v=FeatureUnion(vectorizers());X=v.fit_transform(x);cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=957).split(x,y(tr),[r['family'] for r in tr]))
 from sklearn.pipeline import Pipeline
 trials=[]
 for C in (1,4,16):
  p=Pipeline([('features',FeatureUnion(vectorizers())),('model',LogisticRegression(C=C,max_iter=2000,class_weight='balanced'))]);scores=cross_validate(p,x,y(tr),cv=cv,scoring='f1_macro');trials.append((float(scores['test_score'].mean()),C))
 C=max(trials)[1];m=LogisticRegression(C=C,max_iter=2000,class_weight='balanced').fit(X,y(tr));pred=m.predict(v.transform([r['text'] for r in te]));word,char=v.transformer_list[0][1],v.transformer_list[1][1]
 art={'active':max(trials)[0]>=.90,'activation_threshold_cv_macro_f1':.90,'model_version':'complexity-tfidf-lr-v1','labels':list(m.classes_),'coef':m.coef_.tolist(),'intercept':m.intercept_.tolist(),'word':{'vocab':{k:int(v) for k,v in word.vocabulary_.items()},'idf':word.idf_.tolist()},'char':{'vocab':{k:int(v) for k,v in char.vocabulary_.items()},'idf':char.idf_.tolist()}}
 report={'active':art['active'],'activation_reason':'Grouped validation macro F1 must reach 0.90 before replacing structural complexity rules.','architecture':'Word/character TF-IDF + balanced logistic regression','training_samples':len(tr),'test_samples':len(te),'selected_C':C,'grouped_cv_trials':[{'macro_f1':f,'C':c} for f,c in trials],'test':classification_report(y(te),pred,output_dict=True,zero_division=0),'confusion_matrix':{'labels':list(m.classes_),'matrix':confusion_matrix(y(te),pred,labels=m.classes_).tolist()},'trained':time.time(),'training_loss':float(log_loss(y(tr),m.predict_proba(X),labels=m.classes_)),'limitations':'Coarse author-reviewed labels assigned by task family. Attachment size, domain ambiguity and real-user reasoning effort are not independently labelled. This is not a universal complexity accuracy estimate. No final examples were used to tune C.'}
 Path('backend/app/artifacts/complexity_model.json').write_text(json.dumps(art));Path('docs/results/repair/complexity_training.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
