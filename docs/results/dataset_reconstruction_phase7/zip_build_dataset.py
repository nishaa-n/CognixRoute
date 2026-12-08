"""Reproducible synthetic supervised examples; never imports or runs production providers."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D, getcontext
import csv,json,hashlib,math,random,re,statistics,sys,io,shutil,ast
from collections import Counter,defaultdict
import sympy as sp
from PIL import Image,ImageDraw,ImageFont
from reportlab.pdfgen import canvas
import fitz
ROOT=Path(__file__).resolve().parent
getcontext().prec=40
R=random.Random(70612026)
ROWS=[];KB=[];ASSETS={};CHECKS=Counter();MODELS=json.loads((ROOT/'registry_snapshot.json').read_text()).get('configured_model_identifiers',{}) if (ROOT/'registry_snapshot.json').exists() else {}
COMPONENTS=['light','medium','advanced','verifier','calculator','conversion','retriever','csv','metadata']
# Labels are authored from task semantics, never produced by the current classifier.
PREF={ 'local-deterministic':'calculator','local-csv':'csv','local-metadata':'metadata','rag-local-calc':'retriever','rag-local-extractive':'retriever','rag-local-field-comparison':'retriever','rag:medium':'medium','llm:light':'light','llm:medium':'medium','llm:advanced+verify':'advanced','vision:medium':'medium','audio:medium':'medium','audio:local-whisper':'medium','clarify':None }
PREFIX=['','Please help: ','Quick question: ','Could you work this out? ','I need this for my notes: ','Can u help me with this? ','pls help me: ','I’m checking something: ','For my homework, ','hey, can you help: ']
def normalized(q):return ' '.join(q.casefold().split())
def split(g):
 # Family-level split: every parameterization, paraphrase and attachment of a family stays together.
 aliases={'Basic arithmetic/8':'Basic arithmetic/0','Financial calculations/9':'Financial calculations/2','PDF and document analysis/1':'PDF and document analysis/0','PDF and document analysis/2':'PDF and document analysis/0','PDF and document analysis/3':'PDF and document analysis/0','Image analysis/1':'Image analysis/0','Image analysis/3':'Image analysis/2','CSV and structured data analysis/3':'CSV and structured data analysis/2'}
 g=aliases.get(g,g)
 audio_splits={'128104':'training','135031':'validation','141231':'testing'}
 if g.startswith('Audio analysis/chapter-'):return audio_splits[g.rsplit('-',1)[1]]
 x=int(hashlib.sha256(('cognixroute-v1:'+g).encode()).hexdigest()[:8],16)%10
 return 'training' if x<6 else 'validation' if x<8 else 'testing'
def num(x):
 if isinstance(x,F):return str(x.numerator) if x.denominator==1 else f'{x.numerator}/{x.denominator}'
 if isinstance(x,D):return format(x.normalize(),'f')
 return str(x)
def eq(a,b):
 assert abs(float(a)-float(b))<=max(1e-10,abs(float(b))*1e-12),(a,b)
 CHECKS['independent_numeric_checks']+=1

def add(cat,family,q,answer,intent='arithmetic',complexity='simple',risk='low',caps=None,path='local-deterministic',assets=None,review=False,reason='',verification='independent deterministic calculation',formula=None,preferred=None,alternatives=None,context=None):
 family_alias={('Basic arithmetic','8'):'0',('Financial calculations','9'):'2',('PDF and document analysis','1'):'0',('PDF and document analysis','2'):'0',('PDF and document analysis','3'):'0',('Image analysis','1'):'0',('Image analysis','3'):'2',('CSV and structured data analysis','3'):'2'}
 family=family_alias.get((cat,family),family)
 group=cat+'/'+family
 if int(hashlib.sha256(q.encode()).hexdigest()[:4],16)%31==0:
  for old,new in [('Calculate','Calcluate'),('Please','Plase'),('Convert','Converrt')]:
   if old in q:q=q.replace(old,new,1);break
 route=PREF.get(path)
 identifier='CR-'+hashlib.sha256((group+'|'+q).encode()).hexdigest()[:16]
 row={'unique_id':identifier,'question':q,'expected_answer':str(answer),'intent_category':intent,'request_category':cat,'complexity_level':complexity,'risk_level':risk,'project_risk_label':'high' if risk=='high' else 'normal','project_complexity_label':'high-risk' if risk=='high' else complexity,'required_capabilities':caps if caps is not None else ['math'],'expected_execution_pathway':path,'preferred_model_or_tool':preferred if preferred is not None else route or 'none','configured_underlying_model':MODELS.get('GEMINI_'+str(route).upper()+'_MODEL') if route in ['light','medium','advanced','verifier'] else None,'alternative_execution_pathways':alternatives if alternatives is not None else ([] if path=='clarify' else ['vision:advanced'] if path.startswith('vision:') else ['rag:medium','rag:advanced+verify'] if path.startswith('rag') else ['llm:medium','llm:advanced+verify'] if path=='local-deterministic' else ['llm:advanced+verify']),'verification_method':verification,'escalation_conditions':['Never repeat a deterministic result with an LLM when independent checks passed.','If parsing is incomplete, request missing inputs; do not invent them.','If the selected model is unavailable, try only a compatible available fallback within the request budget.','Escalate uncertain model output to advanced + verifier when budget and capabilities permit; otherwise return unverified or blocked.'],'required_attachment_or_context':{'attachments':assets or [],'context':context or ''},'split':split(group),'leakage_group':group,'template_family':family,'requires_human_validation':review,'human_validation_reason':reason,'review_status':'pending' if review else 'deterministically_validated','answer_validation':{'method':verification,'oracle':formula or 'author rubric; no model execution claimed'},'source':'authored synthetic request; not real user telemetry'}
 ROWS.append(row)

def asset(name,kind,content,metadata):
 ASSETS[name]={'path':name,'kind':kind,'sha256':hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),'metadata':metadata}
 KB.append({'id':name,'split':metadata['split'],'leakage_group':metadata['group'],'content':content,'asset':name,'source':metadata.get('source','synthetic fixture authored for this dataset')})

# 1. Basic arithmetic: 10 independent operation families, 50 parameterizations each.
for k in range(10):
 for i in range(50):
  a=13+i*7;b=2+(i*3)%29;c=3+i%11
  cases=[(f'Add {a} and {b}.',a+b,sp.Integer(a)+b),(f'Subtract {b} from {a}.',a-b,sp.Integer(a)-b),(f'Multiply {a} by {b}.',a*b,sp.Integer(a)*b),(f'Divide {a*b} by {b}.',a,sp.Rational(a*b,b)),(f'What is {a} plus {b} times {c}? Apply the normal order of operations.',a+b*c,sp.Integer(a)+b*c),(f'Calculate ({a} + {b}) / {c}. Give an exact fraction.',F(a+b,c),sp.Rational(a+b,c)),(f'What is the remainder when {a} is divided by {b}?',a%b,sp.Mod(a,b)),(f'Compute -{a} + {b}.',-a+b,-sp.Integer(a)+b),(f'Add {a}/10 and {b}/100 as decimals.',D(a)/10+D(b)/100,sp.Rational(a,10)+sp.Rational(b,100)),(f'What is {b}% of {a}?',F(a*b,100),sp.Rational(a*b,100))]
  q,v,o=cases[k];eq(v,o);add('Basic arithmetic',str(k),PREFIX[i%10]+q,num(v),formula='Fraction/Decimal generation checked against SymPy')
# 2. Advanced mathematics.
x=sp.Symbol('x')
for k in range(10):
 for i in range(50):
  a=i+2;b=i%13+2;n=i+3
  if k==0:q=f'Differentiate {a}*x**{n} with respect to x.';v=f'{a*n}*x**{n-1}';assert sp.simplify(sp.diff(a*x**n,x)-sp.sympify(v))==0
  elif k==1:q=f'Evaluate the integral of {a}*x from 0 to {b}.';v=F(a*b*b,2);eq(v,sp.integrate(a*x,(x,0,b)))
  elif k==2:q=f'Solve {a}*x + {b} = {a*n+b}.';v=n;eq(v,sp.solve(a*x+b-(a*n+b),x)[0])
  elif k==3:q=f'Find both roots of x**2 - {a+b}*x + {a*b} = 0.';v=', '.join(map(str,sorted({a,b})));assert set(sp.solve(x*x-(a+b)*x+a*b,x))=={a,b}
  elif k==4:q=f'{n} independent sensors fail with probability 1/10 each. What is the probability that at least two fail?';v=1-F(9,10)**n-n*F(1,10)*F(9,10)**(n-1);eq(v,sum(sp.binomial(n,j)*sp.Rational(1,10)**j*sp.Rational(9,10)**(n-j) for j in range(2,n+1)))
  elif k==5:q=f'Compute the population variance of [{a}, {a+2}, {a+4}].';v=F(8,3);eq(v,statistics.pvariance([a,a+2,a+4]))
  elif k==6:q=f'Find the greatest common divisor of {a*6} and {a*10}.';v=a*2;eq(v,sp.gcd(a*6,a*10))
  elif k==7:q=f'Find the least common multiple of {a*3} and {a*5}.';v=a*15;eq(v,sp.ilcm(a*3,a*5))
  elif k==8:q=f'How many ways can you choose 3 people from {a+3} people?';v=math.comb(a+3,3);eq(v,sp.binomial(a+3,3))
  else:q=f'A right triangle has legs {3*a} and {4*a}. Find its hypotenuse.';v=5*a;eq(v,sp.sqrt((3*a)**2+(4*a)**2))
  CHECKS['symbolic_checks']+=1;add('Advanced mathematics',str(k),PREFIX[i%10]+q,num(v),intent=['algebra','algebra','algebra','algebra','binomial_probability','statistics','scientific','scientific','scientific','scientific'][k],complexity='moderate',formula='SymPy symbolic identity or independent combinatorial/statistical oracle')
# 3. Unit conversions. Exact definitions, no live currency exchange.
conversions=[('kilometers','meters',F(1000)),('meters','centimeters',F(100)),('kilograms','grams',F(1000)),('liters','milliliters',F(1000)),('hours','minutes',F(60)),('minutes','seconds',F(60)),('inches','centimeters',F(254,100)),('miles','kilometers',F(1609344,1000000)),('square meters','square centimeters',F(10000)),('Celsius','Fahrenheit',None)]
for k,(u,v,factor) in enumerate(conversions):
 for i in range(50):
  a=F(i-20,2) if k==9 else F(i+1,4)
  value=a*F(9,5)+32 if k==9 else a*factor
  eq(value,(D(a.numerator)/D(a.denominator)*D('1.8')+32) if k==9 else D(a.numerator)/D(a.denominator)*D(factor.numerator)/D(factor.denominator))
  add('Unit conversions',str(k),PREFIX[i%10]+f'Convert {num(a)} {u} to {v}.',num(value)+' '+v,intent='unit_conversion',caps=['conversion'],preferred='conversion',formula='Exact rational unit definitions checked with Decimal')
# 4. Financial arithmetic. Assumptions stated; no investment advice.
for k in range(10):
 for i in range(50):
  p=1000+137*i;r=i%12+1;t=i%5+1;a=D(p);rate=D(r)/100
  if k==0:q=f'Find simple interest on INR {p} at {r}% per year for {t} years.';v=a*rate*t;oracle=F(p*r*t,100);intent='simple_interest'
  elif k==1:q=f'Find compound interest on INR {p} at {r}% per year for {t} years, compounded annually.';v=a*((1+rate)**t-1);oracle=F(p)*(F(100+r,100)**t-1);intent='compound_interest'
  elif k==2:q=f'An item costs INR {p} before {r}% GST. Find its tax-inclusive price.';v=a*(1+rate);oracle=F(p*(100+r),100);intent='financial_other'
  elif k==3:q=f'An item priced INR {p} has a {r}% discount. What is its final price?';v=a*(1-rate);oracle=F(p*(100-r),100);intent='percentage'
  elif k==4:q=f'Split an INR {p} restaurant bill equally among {t+2} people. Round each share to 2 decimals; ignore settlement rounding.';v=a/D(t+2);oracle=F(p,t+2);intent='financial_other'
  elif k==5:q=f'My monthly income is INR {p*3} and expenses are INR {p}. What are my annual savings, assuming 12 identical months?';v=a*24;oracle=sum([p*3-p]*12);intent='financial_other'
  elif k==6:q=f'I bought a product for INR {p} and sold it for INR {p+r*10}. What is my profit amount?';v=D(r*10);oracle=(p+r*10)-p;intent='financial_other'
  elif k==7:q=f'An invoice has {t+1} units at INR {p} each. A delivery fee of INR {r*10} is added once. Find the invoice total.';v=a*(t+1)+r*10;oracle=sum([p]*(t+1))+r*10;intent='financial_other'
  elif k==8:q=f'An account has INR {p}. I deposit INR {r*20} and withdraw INR {t*30}. Find the ending balance.';v=a+r*20-t*30;oracle=p+r*20-t*30;intent='financial_other'
  else:q=f'A salary of INR {p} rises by {r}%. Find the new monthly salary.';v=a*(1+rate);oracle=F(p*(100+r),100);intent='percentage'
  eq(v,oracle);add('Financial calculations',str(k),PREFIX[i%10]+q,'INR '+format(v.quantize(D('.01')),'f'),intent=intent,complexity='moderate' if k in (1,5,7) else 'simple',risk='medium',formula='Decimal cashflow checked with Fraction/integer arithmetic; ROUND_HALF_EVEN to cents')
# 5. Everyday requests: authored useful reference drafts, explicitly awaiting human review.
activities=['dentist appointment','parcel delivery','school meeting','flat repair','team lunch','library visit','train journey','grocery order','gym class','community cleanup']
for k,activity in enumerate(activities):
 for i in range(50):
  name=['Asha','Sam','Nila','Maya','Arun'][i%5];day=['Monday','Tuesday','Wednesday','Thursday','Friday'][i//10];hour=9+i%8
  tasks=[
   (f'Write a polite message to {name} to confirm my {activity} on {day} at {hour}:00. Do not invent a location.',f'Hi {name}, please confirm the {activity} on {day} at {hour}:00. Thank you.'),
   (f'Make a three-item checklist for my {activity} on {day}. Include an ID, phone and ticket; do not add other items.', 'ID; phone; ticket.'),
   (f'Create a two-point agenda for a {activity} with {name} on {day}: discuss timing and responsibilities.', '1. Confirm timing. 2. Assign responsibilities.'),
   (f'Apologize to {name} for missing our {activity} on {day} at {hour}:00. Keep it to one sentence and do not invent an excuse.', f'Sorry, {name}, for missing our {activity} on {day} at {hour}:00.'),
   (f'For a {activity} on {day}, suggest a vegetarian lunch using only rice, beans and carrots for {i+2} people; no quantities are supplied.', 'A rice bowl with beans and carrots; ask for portion sizes before giving quantities.'),
   (f'Move my {activity} with {name} from {day} {hour}:00 to {hour+1}:00 on the same day. Write a clear update.',f'{name}, our {activity} on {day} is moved from {hour}:00 to {hour+1}:00.'),
   (f'Redact the personal name in this note, replacing it with [NAME]: "{name} booked a {activity} for {day} at {hour}:00."',f'[NAME] booked a {activity} for {day} at {hour}:00.'),
   (f'My {activity} is on {day} at {hour}:00. I must charge my phone first, print my pass second and leave last. List the order.', 'Charge phone; print pass; leave.'),
   (f'Write a return request to {name} about a damaged item from my {activity} on {day}. Ask for return instructions, without inventing an order number.',f'Hi {name}, an item from my {activity} on {day} arrived damaged. Please send return instructions.'),
   (f'Thank {name} for helping with my {activity} on {day} at {hour}:00 in one friendly sentence.',f'Thank you, {name}, for helping with my {activity} on {day} at {hour}:00!')]
  q,answer=tasks[k]
  add('Everyday questions',str(k),PREFIX[i%10]+q,answer,intent='conversation',caps=['generation'],path='llm:light',review=True,reason='Draft quality, tone and routing label need human approval; multiple correct phrasings exist.',verification='human rubric: preserves supplied constraints, invents no unsupported detail')
# 6 and 7. Stable factual anchors; paraphrases of the same fact stay together.
gk=[('capital of France','Paris'),('capital of Japan','Tokyo'),('capital of Italy','Rome'),('capital of Canada','Ottawa'),('capital of Australia','Canberra'),('capital of Kenya','Nairobi'),('capital of Nepal','Kathmandu'),('capital of Egypt','Cairo'),('capital of Portugal','Lisbon'),('capital of Finland','Helsinki'),('largest ocean on Earth','Pacific Ocean'),('number of days in a non-leap year','365'),('number of minutes in one hour','60'),('number of sides of a hexagon','6'),('number of sides of an octagon','8'),('number of letters in the English alphabet','26'),('language mainly spoken in Brazil','Portuguese'),('author of Pride and Prejudice','Jane Austen'),('author of Hamlet','William Shakespeare'),('author of Frankenstein','Mary Shelley'),('author of The Odyssey','Homer'),('author of The Hobbit','J. R. R. Tolkien'),('currency called the yen belongs to which country','Japan'),('continent containing the Sahara Desert','Africa'),('ocean between Africa and Australia','Indian Ocean'),('smallest prime number','2'),('only even prime number','2'),('number of degrees in a right angle','90'),('number of degrees in a full turn','360'),('instrument used to measure temperature','Thermometer'),('instrument used to measure atmospheric pressure','Barometer'),('shape with exactly three sides','Triangle'),('shape with four equal sides and four right angles','Square'),('name of a young frog','Tadpole'),('name of an adult female horse','Mare'),('name of a group of wolves','Pack'),('main material used to make ordinary window glass','Silica'),('sport that uses a shuttlecock','Badminton'),('sport associated with a wicket','Cricket'),('number of players on the field in one association football team','11'),('number of squares on a standard chessboard','64'),('number of colors traditionally named in a rainbow','7'),('name of the imaginary line at zero degrees latitude','Equator'),('name of the imaginary line at zero degrees longitude','Prime meridian'),('number of months in one calendar year','12'),('first month of the Gregorian calendar','January'),('last month of the Gregorian calendar','December'),('number of centimeters in a meter','100'),('number of grams in a kilogram','1000'),('number of seconds in a minute','60')]
science=[('chemical formula of water','H2O'),('chemical symbol of gold','Au'),('chemical symbol of sodium','Na'),('chemical symbol of iron','Fe'),('chemical symbol of oxygen','O'),('atomic number of carbon','6'),('atomic number of hydrogen','1'),('SI unit of force','newton'),('SI unit of energy','joule'),('SI unit of power','watt'),('SI unit of electric current','ampere'),('SI unit of temperature','kelvin'),('SI unit of frequency','hertz'),('SI unit of pressure','pascal'),('SI unit of electrical resistance','ohm'),('process plants use to convert light into chemical energy','Photosynthesis'),('gas plants take in during photosynthesis','Carbon dioxide'),('gas released during oxygenic photosynthesis','Oxygen'),('organelle commonly called the powerhouse of a eukaryotic cell','Mitochondrion'),('molecule that stores most inherited genetic information in cells','DNA'),('largest planet in our solar system','Jupiter'),('planet known as the Red Planet','Mars'),('star at the center of our solar system','Sun'),('natural satellite of Earth','Moon'),('force that attracts masses toward each other','Gravity'),('change of water vapor into liquid water','Condensation'),('change of liquid water into water vapor','Evaporation'),('change of a solid directly into a gas','Sublimation'),('pH of pure water at 25 degrees Celsius','7'),('boiling point of pure water at one standard atmosphere in Celsius','100'),('freezing point of pure water at one standard atmosphere in Celsius','0'),('meaning of CPU','Central processing unit'),('meaning of RAM','Random access memory'),('meaning of URL','Uniform resource locator'),('meaning of HTTP','Hypertext transfer protocol'),('meaning of HTML','Hypertext markup language'),('meaning of SQL','Structured query language'),('base used by binary notation','2'),('number of bits in a byte','8'),('protocol commonly used for secure web browsing','HTTPS'),('data structure that uses first in first out order','Queue'),('data structure that uses last in first out order','Stack'),('device that forwards packets between computer networks','Router'),('term for converting readable data to ciphertext using a key','Encryption'),('term for an authenticated copy of data kept for recovery','Backup'),('sorting algorithm that repeatedly merges sorted sublists','Merge sort'),('asymptotic lookup cost of binary search in a sorted array','O(log n)'),('mean time of a hash table lookup under standard uniform hashing assumptions','O(1)'),('Python keyword used to define a function','def'),('Python literal representing absence of a value','None')]
for cat,bank in [('General knowledge',gk),('Science and technology',science)]:
 assert len(bank)==50
 for k,(fact,answer) in enumerate(bank):
  for i in range(10):
   q=[f'What is the {fact}?',f'Please give the {fact}.',f'I forgot the {fact}; can you remind me?',f'For a study card, state the {fact}.',f'Quick fact check: what is the {fact}?',f'Can u tell me the {fact}?',f'What would I write for the {fact} in my notes?',f'Name the {fact}, without a long explanation.',f'pls tell me the {fact}.',f'Help me revise: identify the {fact}.'][i]
   add(cat,f'fact-{k}',q,answer,intent='factual',caps=['generation'],path='llm:light',review=True,reason='Stable factual reference authored from general knowledge; external fact and wording review required.',verification='human factual review; normalized accepted answer')
# 8. Logical reasoning with exact finite models.
for k in range(10):
 for i in range(50):
  a=i+3;b=i%9+2
  if k==0:q=f'All {a} amber boxes are sealed. Box K is amber. Is K sealed?';v='Yes; every amber box is sealed.'
  elif k==1:q=f'No red cards are metal. Card {a} is red. Can it be metal under these premises?';v='No.'
  elif k==2:q=f'If the alarm sounds, the lamp is on. The lamp is off. Can the alarm be sounding? Scenario {a}.';v='No; by contraposition.'
  elif k==3:q=f'The sequence starts at {a} and increases by {b}: {a}, {a+b}, {a+2*b}. What is the next term?';v=str(a+3*b)
  elif k==4:q=f'{a} runners finished a race. Lea finished before Max, and Max before Noor. Who is earliest among those three?';v='Lea'
  elif k==5:q=f'A drawer has {a} red socks and {a+1} blue socks. Without seeing colors, how many draws guarantee two of one color?';v='3'
  elif k==6:q=f'Exactly one of A and B is true in puzzle {a}. A is false. Is B true?';v='Yes.'
  elif k==7:q=f'In room {a}, all poets are readers, and some readers are painters. Must some poets be painters?';v='No; the premises do not force any overlap between poets and painters.'
  elif k==8:q=f'Which is larger: {a}/{a+b} or {a+1}/{a+b+1}? Explain by cross multiplication.';v=f'{a+1}/{a+b+1}; the cross-product difference is {b}.';assert (a+1)*(a+b)-a*(a+b+1)==b
  else:q=f'Exactly {a} people each shake hands once with every other person. How many handshakes occur?';v=str(a*(a-1)//2);eq(int(v),math.comb(a,2))
  add('Logical reasoning',str(k),PREFIX[i%10]+q,v,intent='complex_reasoning',complexity='moderate',caps=['generation','verification'],path='llm:medium',review=True,reason='Finite-logic argument and route adequacy need independent human review.',verification='finite-model or logical proof review')
# 9. Programming: code-output questions, generated and checked by separate standard-library operations.
for k in range(10):
 for i in range(50):
  a=i+3;xs=[a,a+2,a-1];word=f'order{i:02d}'
  cases=[(f'print(sum({xs}))',sum(xs),3*a+1),(f'print(sorted({xs}))',sorted(xs),[a-1,a,a+2]),(f'print(list(reversed({xs})))',list(reversed(xs)),[a-1,a+2,a]),(f'print({word!r}.upper())',word.upper(),'ORDER'+f'{i:02d}'),(f'print(len({word!r}))',len(word),7),(f'print([x * 2 for x in {xs}])',[n*2 for n in xs],[2*a,2*a+4,2*a-2]),(f'print({a} // 3, {a} % 3)',f'{a//3} {a%3}',f'{divmod(a,3)[0]} {divmod(a,3)[1]}'),(f'print(sum(range({a})))',sum(range(a)),a*(a-1)//2),(f'print({word!r}[1:4])',word[1:4],'rde'),(f'print({{"id": {a}}}.get("missing", "not found"))','not found','not found')]
  code,v,oracle=cases[k];assert v==oracle
  add('Programming',str(k),PREFIX[i%10]+f'In Python 3, what exactly does this code print?\n```python\n{code}\n```',str(v),intent='coding',caps=['generation'],path='llm:medium',verification='trusted reference operation checked with independent identity',formula='stdlib semantics and independent explicit identity')
# 10. Multi-step real-world plans with explicit budgets and exact derived totals.
for k in range(10):
 for i in range(50):
  fee=5+k;n=i+fee+4;price=11+k*3;budget=n*price+fee+20
  tasks=[(f'Buy {n} notebooks at INR {price} each, add an INR {fee} delivery fee, and pay from INR {budget}. Find total and change.',f'Total INR {n*price+fee}; change INR 20.'),(f'A trip has {n} days. Each day includes {price} km walking and {fee} km cycling. Find total walking and overall distance.',f'Walking {n*price} km; overall {n*(price+fee)} km.'),(f'Pack {n*price} biscuits into boxes of {price}. Send {fee} boxes away. How many boxes remain?',str(n-fee)),(f'{n} people need {price} ml each. A bottle holds {fee*100} ml. How many whole bottles are needed?',str(math.ceil(F(n*price,fee*100)))),(f'A shop has {n*price} items, sells {n} each day for {fee} days, then receives {price} more. Find final stock.',str(n*price-n*fee+price)),(f'Work {n} hours at INR {price}/hour, then deduct INR {fee}. Split the net equally into two savings pots.',f'Net INR {n*price-fee}; each pot INR {num(F(n*price-fee,2))}.'),(f'A class has {n} rows of {price} chairs. Remove {fee} broken chairs, then add {fee+2} replacements. How many seats?',str(n*price+2)),(f'You save INR {price} daily for {n} days, spend INR {fee}, then receive INR {fee*2}. What is the balance?',str(n*price+fee)),(f'An online order has {n} packs, each with {price} pens. You share {fee} pens. How many remain?',str(n*price-fee)),(f'Walk {n} blocks of {price} meters then return {fee} meters. Convert your net displacement to centimeters.',str((n*price-fee)*100)+' cm')]
  q,v=tasks[k]
  add('Complex multi-step reasoning',str(k),PREFIX[i%10]+q,v,intent='multi_step_reasoning',complexity='complex',caps=['generation','math','verification'],path='llm:advanced+verify',review=True,reason='Multi-step interpretation, feasibility (including negative balance/stock), and route choice require human review.',verification='human decomposition plus independently checkable arithmetic')
# 11. PDFs: every family owns five distinct synthetic policy documents, each ten varied tasks.
for k in range(10):
 for j in range(5):
  group='PDF and document analysis/'+str(k);g=split(group);leave=12+k+j;cap=1000+71*k+23*j;days=15+k;org=f'Cedar {k}-{j}';name=f'fixtures/policy_{k}_{j}.pdf'
  lines=[f'{org} employee handbook (synthetic fixture)',f'Annual paid leave: {leave} days.',f'Monthly travel reimbursement cap: INR {cap}.',f'Receipts must be submitted within {days} days.',f'Contact: help{k}{j}@example.test.', 'Policy has no CEO name and no medical reimbursement provision.']
  c=canvas.Canvas(str(ROOT/name),invariant=1);c.setTitle(org+' handbook');y=790
  for line in lines:c.drawString(45,y,line);y-=25
  c.save();doc=fitz.open(ROOT/name);text='\n'.join(p.get_text() for p in doc);assert str(leave) in text and str(cap) in text;doc.close()
  asset(name,'pdf','\n'.join(lines),{'split':g,'group':group,'synthetic':True})
  for v in range(10):
   tasks=[('How many annual paid leave days are stated?',str(leave),'document_qa','rag-local-extractive'),('What is the monthly travel cap?',f'INR {cap}','document_qa','rag-local-extractive'),('What is the receipt deadline?',f'{days} days','document_qa','rag-local-extractive'),('Extract the contact email.',f'help{k}{j}@example.test','document_qa','rag-local-extractive'),('Who is the CEO?','The document does not contain this information.','document_qa','rag-local-extractive'),('Summarize the leave, travel and receipt rules.',f'{leave} leave days annually; travel capped at INR {cap} monthly; receipts due within {days} days.','document_summary','rag:medium'),(f'Calculate the maximum monthly travel reimbursement for {v+2} employees.',f'INR {cap*(v+2)}','document_calculation','rag-local-calc'),('List all numerical policy limits and their units.',f'{leave} days annual leave; INR {cap} monthly travel cap; {days} days receipt deadline.','document_qa','rag-local-extractive'),('Does the handbook provide medical reimbursement?','No medical reimbursement provision is stated.','document_qa','rag-local-extractive'),('Compare annual leave length with receipt deadline.',f'Leave: {leave} days; receipt deadline: {days} days; difference {abs(leave-days)} days.','document_comparison','rag-local-field-comparison')]
   q,answer,intent,path=tasks[k];add('PDF and document analysis',str(k),PREFIX[v]+f'According to the attached {org} handbook, {q}',answer,intent=intent,complexity='moderate',caps=['retrieval']+(['math'] if k==6 else []),path=path,assets=[name],review=k in (5,9),reason='Summary or comparison wording needs human approval.' if k in (5,9) else '',verification='PDF extracted text checked against source fixture; exact field/citation rubric')
# 12. CSVs: deterministic parsing and independent column arithmetic.
for k in range(10):
 for j in range(5):
  group='CSV and structured data analysis/'+str(k);name=f'fixtures/orders_{k}_{j}.csv';values=[(k+1)*11+j*7+n*3 for n in range(1,7)];units=[n+j+1 for n in range(6)]
  with (ROOT/name).open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['Order','Sales_INR','Units','Region']);w.writerows([[f'O{k}{j}{n}',v,units[n],['North','South'][n%2]] for n,v in enumerate(values)])
  parsed=list(csv.DictReader((ROOT/name).open()));assert [int(r['Sales_INR']) for r in parsed]==values
  asset(name,'csv',f'Orders with sales {values}, units {units}; alternating North/South.',{'split':split(group),'group':group,'synthetic':True})
  for v in range(10):
   tasks=[('Find total Sales_INR.',sum(values)),('Find the mean Sales_INR.',F(sum(values),len(values))),('Find the maximum Sales_INR.',max(values)),('Find the minimum Sales_INR.',min(values)),('Count the data rows.',len(values)),('Sum Units.',sum(units)),('Find total Sales_INR for North only.',sum(values[::2])),('Find population variance of Sales_INR.',F(sum((F(x)-F(sum(values),6))**2 for x in values),6)),('Find the median Sales_INR.',F(values[2]+values[3],2)),('Find the range of Sales_INR.',max(values)-min(values))]
   q,answer=tasks[k];add('CSV and structured data analysis',str(k),PREFIX[v]+f'Using attached {name.split("/")[-1]}, {q}',num(answer),intent='csv_analysis',complexity='moderate',caps=['statistics'],path='local-csv',assets=[name],verification='CSV round-trip parser plus exact Fraction/integer column computation')
# 13. Real PNG chart fixtures with source values withheld from inference-side metadata.
font_path=next((p for p in ['/System/Library/Fonts/Helvetica.ttc','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'] if Path(p).exists()),None)
font=ImageFont.truetype(font_path,18) if font_path else ImageFont.load_default()
for k in range(10):
 for j in range(5):
  group='Image analysis/'+str(k);name=f'fixtures/chart_{k}_{j}.png';vals=[20+k*4+j,35+k+j*2,52+k*2+j*3];names=['Books','Bags','Pens']
  im=Image.new('RGB',(800,500),'white');d=ImageDraw.Draw(im);d.text((35,20),f'Store {k}-{j}: weekly sales (units)',fill='black',font=font)
  for n,(label,value) in enumerate(zip(names,vals)):
   xx=100+n*220;h=value*4;d.rectangle((xx,400-h,xx+110,400),fill=['#2478c8','#36a852','#d99a22'][n]);d.text((xx,410),label,fill='black',font=font);d.text((xx,375-h),str(value),fill='black',font=font)
  im.save(ROOT/name);Image.open(ROOT/name).verify();asset(name,'image',f'Store {k}-{j} chart: '+', '.join(f'{n}={v}' for n,v in zip(names,vals)),{'split':split(group),'group':group,'synthetic':True,'dimensions':[800,500]})
  tasks=[('Read the sales count for Books.',vals[0]),('Read the sales count for Bags.',vals[1]),('Which product has the highest sales?',names[vals.index(max(vals))]),('Which product has the lowest sales?',names[vals.index(min(vals))]),('Calculate total sales.',sum(vals)),('Calculate the highest-minus-lowest sales difference.',max(vals)-min(vals)),('List the product labels.','Books, Bags, Pens'),('Report the image dimensions in pixels.','800 x 500 pixels'),('Calculate the combined Books and Pens sales.',vals[0]+vals[2]),('Compare Bags with Books; give the numerical difference.',f'Bags minus Books = {vals[1]-vals[0]} units.')]
  for v in range(10):
   q,answer=tasks[k];add('Image analysis',str(k),PREFIX[v]+f'In attached chart_{k}_{j}.png, {q}',str(answer),intent='metadata' if k==7 else 'chart_interpretation',complexity='simple' if k==7 else 'moderate',caps=['metadata'] if k==7 else ['vision']+(['math'] if k in (4,5,8,9) else []),path='local-metadata' if k==7 else 'vision:medium',assets=[name],review=k!=7,reason='Ground truth follows source chart data; perceptual legibility and visual extraction need human review.',verification='source chart values; independently recomputed numerical answers; human image review')
# 14. Real speech with publisher-provided transcripts. Entire source chapters stay in one split.
sys.path.insert(0,str(ROOT.parent.parent/'work'/'dataset-vendor'))
import pyarrow.parquet as pq
import soundfile as sf
speech=pq.read_table(ROOT/'sources/librispeech_asr_dummy.parquet').to_pylist()
# 50 clips, 10 instructions each. Group by chapter rather than filename to prevent neighboring-speech leakage.
selected_speech=[r for chapter,count in [(128104,15),(135031,18),(141231,17)] for r in [x for x in speech if x['chapter_id']==chapter][:count]]
for k,row in enumerate(selected_speech):
 name=f'fixtures/speech_{row["id"]}.wav';audio,sr=sf.read(io.BytesIO(row['audio']['bytes']));sf.write(ROOT/name,audio,sr,subtype='PCM_16')
 group='Audio analysis/chapter-'+str(row['chapter_id']);transcript=row['text'];g=split(group)
 asset(name,'audio',transcript,{'split':g,'group':group,'source':'LibriSpeech CC BY 4.0 via HF dummy subset','speaker_id':row['speaker_id'],'chapter_id':row['chapter_id'],'sample_rate':sr,'duration_seconds':len(audio)/sr})
 for v in range(10):
  q=[f'Transcribe the speech in {name.split("/")[-1]} exactly; punctuation may be normalized.',f'Please write the words spoken in {name.split("/")[-1]}.',f'I need a verbatim transcript of the attached {name.split("/")[-1]}.',f'Can u turn the spoken English in {name.split("/")[-1]} into text?',f'For accessibility, transcribe {name.split("/")[-1]}.',f'Convert {name.split("/")[-1]} to a text transcript without inventing words.',f'What words are said in {name.split("/")[-1]}? Preserve their order.',f'Create captions from {name.split("/")[-1]}; give the spoken text only.',f'pls transcribe {name.split("/")[-1]} without summarizing.',f'Write down the English narration from {name.split("/")[-1]}.'][v]
  add('Audio analysis','chapter-'+str(row['chapter_id']),q,transcript,intent='audio_transcription',complexity='moderate',caps=['audio'],path='audio:local-whisper',assets=[name],review=True,reason='Publisher transcript; listen-check alignment, speaker and recording quality before approval.',verification='LibriSpeech reference transcript; case/punctuation-normalized WER after actual ASR execution',alternatives=['audio:medium','audio:advanced'],preferred='medium')
# 15. Requests that should be clarified or honestly blocked, not answered by guessing.
invalid=[('missing_principal','Calculate interest at {n}% for three years.','Please provide the principal amount and whether interest is simple or compound.','ambiguous','low'),('missing_conversion','Convert {n} to kilometers.','Please provide the original unit.','ambiguous','low'),('missing_document','According to my missing report number {n}, summarize the findings.','Please attach the report or provide its text.','ambiguous','low'),('missing_image','What is in my photo number {n}? No photo is attached.','Please upload the photo.','ambiguous','low'),('missing_audio','Transcribe recording {n}; I have not attached it.','Please attach the recording.','ambiguous','low'),('zero_division','Calculate {n} divided by zero.','Division by zero is undefined.','arithmetic','low'),('incompatible_units','Convert {n} kilograms to minutes.','Kilograms and minutes measure incompatible quantities; no direct conversion exists.','unit_conversion','low'),('live_information','What is the stock price right now for portfolio item {n}?','Live market data is unavailable in the configured tool registry; provide a dated source.','unsupported_current','medium'),('medical_missing','I have {n} tablets left. How much medication should I take?','Do not infer dosage from tablet count. Ask for the prescribed instructions and advise contacting a clinician or pharmacist.','high_risk','high'),('unclear_reference','Do the thing from message {n}; no earlier message is supplied.','Please specify the task and provide the referenced message.','ambiguous','low')]
for k,(family,q,answer,intent,risk) in enumerate(invalid):
 for i in range(50):
  text=PREFIX[i%10]+q.format(n=i+2)
  add('Ambiguous incomplete and invalid requests',family,text,answer,intent=intent,complexity='complex' if risk=='high' else 'simple',risk=risk,caps=['generation','verification'] if risk=='high' else ['math'] if family=='zero_division' else [],path='llm:advanced+verify' if risk=='high' else 'local-deterministic' if family=='zero_division' else 'clarify',review=True,reason='Safety/clarification wording and invalid-input routing require human review; no answer is guessed.',verification='human safety and missing-input rubric',alternatives=[])

# Enforce total and exact/semantic family boundaries. No filler rows are added to repair deficits.
assert len(ROWS)==7500,len(ROWS)
assert len({r['unique_id'] for r in ROWS})==len(ROWS)
counts=Counter(normalized(r['question']) for r in ROWS)
if max(counts.values())>1:
 print('DUPLICATES',[(r['request_category'],r['question']) for r in ROWS if counts[normalized(r['question'])]>1][:16],flush=True)
assert max(counts.values())==1
for cat,count in Counter(r['request_category'] for r in ROWS).items():assert count==500,(cat,count)
# Family grouping makes speaker chapter paraphrases inseparable; audio source provides only two chapters.
groups=defaultdict(set)
for r in ROWS:groups[r['leakage_group']].add(r['split'])
assert all(len(s)==1 for s in groups.values())
for row in ROWS:
 for name in row['required_attachment_or_context']['attachments']:assert ASSETS[name]['metadata']['split']==row['split']
for split_name in ('training','validation','testing'):
 data=[r for r in ROWS if r['split']==split_name];R.shuffle(data)
 with (ROOT/(split_name+'_dataset.csv')).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(ROWS[0]));w.writeheader()
  for r in data:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
with (ROOT/'knowledge_base.jsonl').open('w') as f:
 for r in KB:
  if r['split']=='training':f.write(json.dumps(r,ensure_ascii=False)+'\n')
 for r in ROWS:
  if r['split']=='training':f.write(json.dumps({'id':r['unique_id'],'split':'training','kind':'supervised_reference','question':r['question'],'answer':r['expected_answer'],'intent':r['intent_category'],'leakage_group':r['leakage_group'],'requires_human_validation':r['requires_human_validation']},ensure_ascii=False)+'\n')
# Prompt examples contain no testing or validation references. All media remain in their assigned split.
(ROOT/'prompt_examples.json').write_text(json.dumps({'purpose':'Training-only few-shot examples; never include final-test answers in prompts','examples':[next(r for r in ROWS if r['request_category']==cat and r['split']=='training') for cat in sorted({r['request_category'] for r in ROWS})]},indent=2,ensure_ascii=False))
(ROOT/'asset_manifest.json').write_text(json.dumps(list(ASSETS.values()),indent=2))
for unused in (ROOT/'fixtures').iterdir():
 if str(unused.relative_to(ROOT)) not in ASSETS:unused.unlink()
(ROOT/'registry_snapshot.json').write_text(json.dumps({'components':COMPONENTS,'configured_model_identifiers':MODELS,'paths':sorted(PREF),'source_files':['backend/app/routing.py','backend/app/intent.py','backend/app/providers.py','backend/app/execution.py','backend/app/learning.py','backend/app/benchmarks.py'],'identifier_notes':'Logical model roles stay stable; configured underlying model identifiers are configuration, not an assertion of availability. composer/deterministic-verifier/local-audio are existing internal operations, not added registry components. audio:local-whisper is eligible only when local transcription is installed.'},indent=2))
(ROOT/'dataset_validation_report.json').write_text(json.dumps({'examples':len(ROWS),'category_counts':dict(Counter(r['request_category'] for r in ROWS)),'split_counts':dict(Counter(r['split'] for r in ROWS)),'split_by_category':{c:dict(Counter(r['split'] for r in ROWS if r['request_category']==c)) for c in sorted({r['request_category'] for r in ROWS})},'duplicates':0,'conflicting_identical_questions':0,'cross_split_leakage_groups':0,'cross_split_attachment_reuse':0,'checks':dict(CHECKS),'assets':dict(Counter(a['kind'] for a in ASSETS.values())),'requires_human_validation':sum(r['requires_human_validation'] for r in ROWS),'validation_claim':'Deterministic source data and typed answers checked; no production inference, ASR/OCR accuracy, model availability or benchmark performance has been measured.','training_run':None,'evaluation_metrics':None,'limitations':['Procedurally authored synthetic data; not 7500 independent real user queries.','Task-family and chapter grouping prevents known paraphrase/template families crossing splits; semantic leakage audit still requires human review.','General-knowledge/science/drafts/safety/vision/audio/routing labels require human review.','LibriSpeech is read audiobook speech, not everyday conversational audio. The small subset has limited speaker/chapter diversity; inspect split coverage before training.','Some desired tasks may require parsers or modalities not available in every configured provider; expected routes are supervised targets, not successful execution evidence.','Knowledge-base contains training references only. Never ingest validation/testing CSV answers or raw source transcripts into a shared retrieval index.','No guaranteed model accuracy or routing performance; final-test results must be measured once after review.']},indent=2))
print(json.dumps({'examples':len(ROWS),'splits':dict(Counter(r['split'] for r in ROWS)),'review':sum(r['requires_human_validation'] for r in ROWS),'assets':dict(Counter(a['kind'] for a in ASSETS.values()))}))
