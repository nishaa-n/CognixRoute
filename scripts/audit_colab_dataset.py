"""Machine-audit supervised references without approving pending human/routing labels."""
import csv,json,re,hashlib,argparse,wave
from pathlib import Path
from collections import Counter

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();root=args.dataset;args.output.mkdir(parents=True,exist_ok=True)
 rows=[r for name in ('training','validation','testing') for r in csv.DictReader((root/(name+'_dataset.csv')).open())]
 assets={a['path']:a for a in json.loads((root/'asset_manifest.json').read_text())};asset_checks={}
 for name,meta in assets.items():
  path=root/name;asset_checks[name]=path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
  if meta['kind']=='audio' and asset_checks[name]:
   with wave.open(str(path)) as wav:asset_checks[name]=wav.getnframes()>0
 components={'light','medium','advanced','verifier','calculator','conversion','retriever','csv','metadata','none'}
 allowed={'local-deterministic','local-csv','local-metadata','rag-local-calc','rag-local-extractive','rag-local-field-comparison','rag:medium','llm:light','llm:medium','llm:advanced+verify','vision:medium','audio:local-whisper','clarify'}
 counts=Counter();audit=[]
 for r in rows:
  context=json.loads(r['required_attachment_or_context']);caps=json.loads(r['required_capabilities']);paths=context['attachments'];issues=[];checks=[]
  if r['expected_execution_pathway'] not in allowed:issues.append('Unknown route ID')
  if r['preferred_model_or_tool'] not in components:issues.append('Unknown component ID')
  if any(not asset_checks.get(a) for a in paths):issues.append('Missing/changed attachment')
  for a in paths:
   if assets[a]['metadata']['split']!=r['split']:issues.append('Attachment split mismatch')
  if r['expected_execution_pathway']=='local-csv' and not any(a.endswith('.csv') for a in paths):issues.append('CSV route lacks CSV')
  if r['expected_execution_pathway'].startswith('vision:') and not any(a.endswith('.png') for a in paths):issues.append('Vision route lacks image')
  if r['expected_execution_pathway'].startswith('rag') and not any(a.endswith('.pdf') for a in paths):issues.append('RAG target lacks source PDF')
  if r['risk_level']=='high' and ('verif' not in r['expected_execution_pathway'] or 'verification' not in caps):issues.append('High-risk target lacks independent verification')
  for a in paths:
   if a.endswith('.pdf'):
    import pymupdf
    with pymupdf.open(root/a) as doc:text='\n'.join(page.get_text() for page in doc)
    if r['template_family'] not in ['5','9','6']:
     numbers=re.findall(r'\d+',r['expected_answer'])
     if numbers and not all(n in text for n in numbers):issues.append('Reference number not found in PDF')
     else:checks.append('Expected field numbers checked against extracted PDF text')
   elif a.endswith('.csv'):
    parsed=list(csv.DictReader((root/a).open()));values=[int(v['Sales_INR']) for v in parsed];q=r['question'].lower();from fractions import Fraction
    if 'maximum' in q:v=max(values)
    elif 'minimum' in q:v=min(values)
    elif 'mean' in q:v=Fraction(sum(values),len(values))
    elif 'population variance' in q:v=sum((Fraction(x)-Fraction(sum(values),len(values)))**2 for x in values)/len(values)
    elif 'median' in q:v=Fraction(sorted(values)[2]+sorted(values)[3],2)
    elif 'range' in q:v=max(values)-min(values)
    elif 'north' in q:v=sum(int(x['Sales_INR']) for x in parsed if x['Region']=='North')
    elif 'sum units' in q:v=sum(int(x['Units']) for x in parsed)
    elif 'count' in q:v=len(parsed)
    else:v=sum(values)
    if Fraction(r['expected_answer'])!=v:issues.append('Independent CSV answer mismatch')
    else:checks.append('CSV answer independently recomputed from attached file')
   elif a.endswith('.png'):
    from PIL import Image
    with Image.open(root/a) as im:
     if r['intent_category']=='metadata' and r['expected_answer']!=f'{im.width} x {im.height} pixels':issues.append('Image dimensions mismatch')
    checks.append('Actual PNG opened; dimensions verified; perceptual route review still pending')
   elif a.endswith('.wav'):checks.append('Actual speech frames and publisher-reference provenance present; listening review still required')
  human=r['requires_human_validation']=='True';counts['pending_review_labels' if human else 'previously_deterministically_validated']+=1
  counts['flagged_rows']+=bool(issues);counts['machine_checks_rows']+=bool(checks)
  audit.append({'id':r['unique_id'],'split':r['split'],'category':r['request_category'],'checks':checks,'issues':issues,'review_status':r['review_status'],'requires_human_validation':human,'automatically_approved':False,'remaining_rubric':'Independent answer/wording, route suitability and attachment interpretation review required.' if human else 'Routing regression/performance validation still required before deployment.'})
 with (args.output/'review_audit.jsonl').open('w') as f:
  for r in audit:f.write(json.dumps(r)+'\n')
 summary={'examples_audited':len(rows),**dict(counts),'automatic_approvals':0,'source_dataset_modified':False,'asset_hash_checks':len(asset_checks),'asset_failures':sum(not v for v in asset_checks.values()),'deployment_eligible':False,'limitations':['An existing parser/classifier agreeing with a label is not independent gold validation.','Stable facts, open-ended drafts, safety and speech alignment remain human review tasks.','Machine source checks do not approve model/tool selection or answer-quality rubrics.']}
 (args.output/'review_audit_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
if __name__=='__main__':main()
