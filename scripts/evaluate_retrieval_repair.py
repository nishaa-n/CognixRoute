"""Small labelled retrieval trial. Queries never train the corpus-only index."""
import os,tempfile,json,math,time
os.environ['NEUROROUTE_DATA']=tempfile.mkdtemp(prefix='nr-retrieval-')
from pathlib import Path
from backend.app import storage,evidence
FACTS=[
('leave','Annual paid leave is 24 days per employee per calendar year.','How many annual paid leave days do employees receive?'),
('probation','The probation period is 90 days from joining.','What is the probation period?'),
('remote','Remote work is allowed 12 days per month.','How many remote work days are allowed each month?'),
('training','The annual employee training allowance is 25000 rupees.','What is the annual training allowance?'),
('certification','Certification reimbursement is 18500 rupees per employee annually.','How much certification reimbursement does an employee receive?'),
('claims','Reimbursement claims must be submitted within 30 days of course completion.','When must course reimbursement claims be submitted?'),
('password','Passwords must contain at least 14 characters.','What is the minimum password length in characters?'),
('retention','Security logs are retained for 180 days.','How long are security logs retained?'),
('incident','Report a suspected security incident within 2 hours.','What is the deadline for reporting a security incident?'),
('backup','Database backups run every 6 hours.','How often do database backups run?'),
('oncall','The on-call engineer acknowledges critical alerts within 10 minutes.','When must the on-call engineer acknowledge critical alerts?'),
('vendor','The vendor contract notice period is 45 days.','How many days notice does the vendor contract require?'),
]
EXTRA=[('leave','How much vacation time is available?'),('password','How long should my login secret be?'),('retention','What is the retention duration of audit records?'),('claims','How soon after finishing a course do I send an expense claim?'),('probation','How long is the initial trial employment period?'),('backup','What is the database backup interval?')]
def main():
 storage.init();ids=[]
 for i,(key,fact,query) in enumerate(FACTS):ids.append(storage.ingest(key+'.txt',[(None,'SECTION '+key.upper()+'\n'+fact)]))
 queries=[(key,q) for key,f,q in FACTS]+EXTRA;results=[]
 for key,q in queries:
  target=ids[[x[0] for x in FACTS].index(key)];hits=storage.retrieve(q,ids,k=5);ranks=[i+1 for i,h in enumerate(hits) if h['document_id']==target];rank=min(ranks) if ranks else None
  answer=evidence.evidence_answer(q,hits,ids)
  results.append({'query':q,'reference_document':target,'reference_key':key,'retrieved':[{'id':h['document_id'],'score':h['relevance'],'citation':h['citation']} for h in hits],'relevant_rank':rank,'recall_at_5':int(bool(rank)),'precision_at_5':len(ranks)/len(hits) if hits else 0,'reciprocal_rank':1/rank if rank else 0,'ndcg_at_5':1/math.log2(rank+1) if rank else 0,'answer':answer,'citation_label_valid':all(h['name'] in h['citation'] for h in hits)})
 report={'cases':len(results),'metrics':{k:sum(r[k] for r in results)/len(results) for k in ('recall_at_5','precision_at_5','reciprocal_rank','ndcg_at_5','citation_label_valid')},'results':results,'limitations':'18 author-labelled fictional-policy queries; not BEIR/DocVQA or a large independent retrieval benchmark. Citation label validity is not answer faithfulness. Synonym-only queries expose limitations of corpus-fitted lexical/latent features.'}
 Path('docs/results/repair/retrieval_evaluation.json').write_text(json.dumps(report,indent=2));print(report['metrics'])
if __name__=='__main__':main()
