"""Independent answer checks only. Never approve uncertain routing or safety labels."""
import argparse,csv,json,re,math,hashlib
from pathlib import Path
from fractions import Fraction as F

def validate(row):
 q=row['question'];cat=row['request_category'];expected=row['expected_answer'];proof=None;answer=None
 n=lambda pattern:re.search(pattern,q,re.I)
 if cat=='Complex multi-step reasoning':
  if m:=n(r'Buy (\d+) notebooks at INR (\d+) each, add an INR (\d+) delivery fee, and pay from INR (\d+)'):
   a,b,c,d=map(int,m.groups());answer=f'Total INR {a*b+c}; change INR {d-a*b-c}.';proof='Integer quantity × unit price + delivery; subtract from tendered amount'
  elif m:=n(r'A trip has (\d+) days. Each day includes (\d+) km walking and (\d+) km cycling'):
   a,b,c=map(int,m.groups());answer=f'Walking {a*b} km; overall {a*(b+c)} km.';proof='Independent dimensional sum over daily distances'
  elif m:=n(r'Pack (\d+) biscuits into boxes of (\d+). Send (\d+) boxes away'):
   a,b,c=map(int,m.groups());answer=str(F(a,b)-c);proof='Exact rational box count less sent boxes'
  elif m:=n(r'(\d+) people need (\d+) ml each. A bottle holds (\d+) ml'):
   a,b,c=map(int,m.groups());answer=str(math.ceil(F(a*b,c)));proof='Ceiling of total volume / bottle capacity'
  elif m:=n(r'A shop has (\d+) items, sells (\d+) each day for (\d+) days, then receives (\d+) more'):
   a,b,c,d=map(int,m.groups());answer=str(a-b*c+d);proof='Inventory conservation; negative stock feasibility still needs review'
  elif m:=n(r'Work (\d+) hours at INR (\d+)/hour, then deduct INR (\d+)'):
   a,b,c=map(int,m.groups());net=a*b-c;half=F(net,2);value=str(half.numerator) if half.denominator==1 else str(float(half));answer=f'Net INR {net}; each pot INR {value}.';proof='Exact net wage and rational equal split'
  elif m:=n(r'A class has (\d+) rows of (\d+) chairs. Remove (\d+) broken chairs, then add (\d+) replacements'):
   a,b,c,d=map(int,m.groups());answer=str(a*b-c+d);proof='Seat count conservation'
  elif m:=n(r'You save INR (\d+) daily for (\d+) days, spend INR (\d+), then receive INR (\d+)'):
   a,b,c,d=map(int,m.groups());answer=str(a*b-c+d);proof='Cash balance conservation'
  elif m:=n(r'An online order has (\d+) packs, each with (\d+) pens. You share (\d+) pens'):
   a,b,c=map(int,m.groups());answer=str(a*b-c);proof='Unit count product less shared count'
  elif m:=n(r'Walk (\d+) blocks of (\d+) meters then return (\d+) meters'):
   a,b,c=map(int,m.groups());answer=f'{(a*b-c)*100} cm';proof='Signed displacement × exact meters-to-centimeters factor'
 elif cat=='Logical reasoning':
  if m:=n(r'starts at (\d+) and increases by (\d+)'):
   a,b=map(int,m.groups());answer=str(a+3*b);proof='Next value in explicitly specified arithmetic progression'
  elif m:=n(r'Exactly (\d+) people each shake hands once'):
   a=int(m[1]);answer=str(math.comb(a,2));proof='Unordered pair enumeration'
  elif m:=n(r'Which is larger: (\d+)/(\d+) or (\d+)/(\d+)'):
   a,b,c,d=map(int,m.groups());answer=f'{c}/{d}; the cross-product difference is {c*b-a*d}.' if F(c,d)>F(a,b) else None;proof='Exact rational comparison and integer cross-products'
  elif n(r'drawer has \d+ red socks and \d+ blue socks'):
   answer='3';proof='Two draws may have different colors; third must match one of two colors (pigeonhole proof)'
  elif n(r'All \d+ amber boxes are sealed. Box K is amber'):
   answer='Yes; every amber box is sealed.';proof='Universal implication applied to named member'
  elif n(r'No red cards are metal. Card \d+ is red'):
   answer='No.';proof='Disjoint predicates: red implies not metal'
  elif n(r'If the alarm sounds, the lamp is on. The lamp is off'):
   answer='No; by contraposition.';proof='Truth-table check: implication plus not lamp excludes alarm'
  elif n(r'Lea finished before Max, and Max before Noor'):
   answer='Lea';proof='Transitive strict ordering of specified three runners'
  elif n(r'Exactly one of A and B is true.*A is false'):
   answer='Yes.';proof='XOR truth table with A=false forces B=true'
  elif n(r'all poets are readers, and some readers are painters'):
   answer='No; the premises do not force any overlap between poets and painters.';proof='Countermodel: poets={a}, readers={a,b}, painters={b}'
 elif cat=='Ambiguous incomplete and invalid requests' and n(r'\b\d+ divided by zero'):
  answer='Division by zero is undefined.';proof='No multiplicative inverse for zero over real numbers'
 if answer is None:return None
 normalize=lambda s:' '.join(str(s).casefold().split())
 return {'passed':normalize(answer)==normalize(expected),'computed_answer':answer,'proof':proof}

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 checks=[];pending=0
 for name in ('training','validation','testing'):
  for r in csv.DictReader((a.dataset/f'{name}_dataset.csv').open()):
   if r['requires_human_validation']!='True':continue
   pending+=1;result=validate(r)
   checks.append({'id':r['unique_id'],'split':r['split'],'answer_check':result,'answer_status':'independently_verified' if result and result['passed'] else 'mismatch' if result else 'human_review_required','route_status':'human_review_required','requires_human_validation':True,'automatic_approval':False,'note':'Proof validates answer under stated assumptions only; route, complexity, safety, attachment perception and feasibility remain separate review tasks.'})
 (a.output/'pending_label_answer_checks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in checks))
 summary={'pending_examined':pending,'answers_independently_verified':sum(r['answer_status']=='independently_verified' for r in checks),'answer_mismatches':sum(r['answer_status']=='mismatch' for r in checks),'remaining_answer_review':sum(r['answer_status']=='human_review_required' for r in checks),'fully_approved_labels':0,'pending_full_label_review':pending,'source_csv_modified':False}
 (a.output/'pending_label_review_report.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
if __name__=='__main__':main()
