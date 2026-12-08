"""Independent seeded numerical references; execute every generated case, keep failures.
No external model is called. This suite measures supported computation, not broad AI accuracy.
"""
import json,math,random,statistics,time
from collections import Counter
from decimal import Decimal,getcontext
from fractions import Fraction
from pathlib import Path
from backend.app import mathtools,units,symbolic
getcontext().prec=40

def main():
 rng=random.Random(61026);cases=[]
 for i in range(15000):
  a,b=rng.randrange(-10000,10000),rng.randrange(1,1000);op=['+','-','*','/'][i%4]
  reference={'+':lambda:Fraction(a)+b,'-':lambda:Fraction(a)-b,'*':lambda:Fraction(a)*b,'/':lambda:Fraction(a,b)}[op]()
  q=f'Calculate {a}{op}{b}'
  cases.append({'id':f'arithmetic-{i}','category':'arithmetic','question':q,'operation':'arithmetic','reference':float(reference),'reference_exact':str(reference)})
 for i in range(10000):
  p=rng.randrange(100,100000);r=rng.randrange(1,16);y=rng.randrange(1,16);compound=bool(i%2)
  value=Decimal(p)*((Decimal(1)+Decimal(r)/100)**y-1) if compound else Decimal(p)*r*y/100
  q=f'Calculate {"compound" if compound else "simple"} interest on {p} at {r}% for {y} years'+(' compounded annually' if compound else '')
  cases.append({'id':f'finance-{i}','category':'finance','question':q,'operation':'compound_interest' if compound else 'simple_interest','reference':float(value.quantize(Decimal('.01'))),'tolerance':.011})
 for i in range(10000):
  a=Decimal(rng.randrange(1,100000))/10;choice=i%5
  source,target,factor=[('km','m',1000),('kg','g',1000),('hours','minutes',60),('liters','mL',1000),('km/h','m/s',Decimal(5)/18)][choice]
  cases.append({'id':f'unit-{i}','category':'unit_conversion','question':f'Convert {a} {source} to {target}','operation':'conversion','reference':float(a*factor),'tolerance':1e-5})
 for i in range(200):
  vals=[rng.randrange(-100,101) for _ in range(7)];stat=['mean','median','variance'][i%3];value=statistics.mean(vals) if stat=='mean' else statistics.median(vals) if stat=='median' else statistics.pvariance(vals)
  cases.append({'id':f'stats-{i}','category':'statistics','question':f'Calculate population {stat} of '+', '.join(map(str,vals)),'operation':'statistics','reference':value,'tolerance':1e-6})
 for i in range(120):
  a,b,c=[rng.randrange(-20,21) for _ in range(3)];q=f'Determinant [[{a},{b}],[{c},1]]'
  cases.append({'id':f'matrix-{i}','category':'matrix','question':q,'operation':'symbolic','reference':a-b*c})
 for i in range(120):
  n=rng.randrange(2,25);k=rng.randrange(1,n+1);percent=rng.randrange(1,99);p=Fraction(percent,100)
  expected=sum(Fraction(math.comb(n,j))*p**j*(1-p)**(n-j) for j in range(k,n+1))
  cases.append({'id':f'probability-{i}','category':'probability','question':f'{n} independent servers each have a {percent}% probability of failure. Calculate the probability of at least {k} failures.','operation':'binomial_probability','reference':float(expected),'tolerance':1e-10})
 output=Path('docs/results/repair');out=(output/'deterministic_cases.jsonl').open('w');results=[];start=time.perf_counter()
 for case in cases:
  then=time.perf_counter();passed=False;value=None;error=None
  try:
   result=units.run(case['question']) if case['operation']=='conversion' else mathtools.run(case['operation'],case['question'])
   verification=units.verify(result) if case['operation']=='conversion' else result['verification']
   value=float(result['value']);passed=math.isclose(value,case['reference'],rel_tol=1e-9,abs_tol=case.get('tolerance',1e-8)) and verification['passed']
  except Exception as e:error=type(e).__name__+': '+str(e)
  row={**case,'actual':value,'passed':bool(passed),'error':error,'duration_ms':(time.perf_counter()-then)*1000};out.write(json.dumps(row)+'\n');results.append(row)
 out.close();categories={}
 for c in sorted(set(r['category'] for r in results)):
  rr=[r for r in results if r['category']==c];categories[c]={'generated':len(rr),'executed':len(rr),'passed':sum(r['passed'] for r in rr),'accuracy':sum(r['passed'] for r in rr)/len(rr)}
 times=sorted(r['duration_ms'] for r in results);report={'generated':len(cases),'executed':len(results),'passed':sum(r['passed'] for r in results),'failed':sum(not r['passed'] for r in results),'categories':categories,'duration_seconds':time.perf_counter()-start,'p95_ms':times[int(.95*len(times))],'failures':[r for r in results if not r['passed']],'note':'Local supported numerical operations only. Not a 100,000-case cross-domain AI benchmark. No Gemini execution or training leakage; all references generated independently with Fraction/Decimal/statistics.'}
 (output/'deterministic_suite.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='failures'},indent=2))
if __name__=='__main__':main()
