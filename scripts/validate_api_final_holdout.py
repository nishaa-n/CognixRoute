"""Fresh supported-task holdout frozen after repair; no outcomes used for training."""
from benchmark_colab_experiment import *
from fractions import Fraction as F

def fresh_cases():
 items=[('Compute 529+864.',529+864),('Compute 2193-784.',2193-784),('Calculate 29*47.',29*47),('Calculate 2940/21.',F(2940,21)),('Calculate (107+83)*4.',(107+83)*4),('Calculate sqrt(7921).',89),('Calculate 13**3.',13**3),('Calculate 22.5% of 2800.',F(225,1000)*2800),('Calculate 7/12+5/18.',F(7,12)+F(5,18)),('Calculate the median of [11,19,32,54].',F(19+32,2)),('Calculate the mean of [6,16,26,44].',F(6+16+26+44,4)),('Calculate population variance of [4,8,10,14].',13),('Calculate population standard deviation of [9,9,9,9].',0),('Convert 6.25 kilometers to meters.',6250),('Convert 20 Celsius to Fahrenheit.',68),('Convert 0.45 meters to centimeters.',45),('Convert 1.75 hours to minutes.',105),('Calculate simple interest on INR 11700 at 3% per year for 4 years.',F(11700*3*4,100)),('An item costs INR 5600 plus 12% GST. Calculate its total price.',F(5600*112,100)),('An item costs INR 4800. Calculate the final price after a 12.5% discount.',4200),('Bought for INR 800 and sold for INR 920. Calculate profit percentage.',15)]
 suite=[]
 for i,(q,v) in enumerate(items):
  e={'type':'numeric','value':float(v),'tolerance':1e-5}
  if 'profit percentage' in q:e['unit']='%'
  suite.append({'id':f'final-holdout-{i}','prompt':q,'expected':e,'category':'deterministic'})
 for key,days in [('a',38),('b',44)]:suite.append({'id':'final-holdout-doc-'+key,'prompt':'According to the attached policy, how many days are allowed for expense receipts?','expected':{'type':'numeric','value':days},'category':'document','document':f'Maple {key} handbook: Annual paid leave is 24 days. Expense receipts must be submitted within {days} days.'})
 suite.extend([{'id':'final-holdout-csv-a','prompt':'What is the total Sales in the attached CSV?','expected':{'type':'numeric','value':217},'category':'csv','csv':'Item,Sales\nA,53\nB,71\nC,93\n'},{'id':'final-holdout-csv-b','prompt':'Find the mean Sales in the attached CSV.','expected':{'type':'numeric','value':31},'category':'csv','csv':'Item,Sales\nA,19\nB,31\nC,43\n'},{'id':'final-holdout-code-a','prompt':'What does Python print for print(bool([False]))?','expected':{'type':'text','accept':['true']},'category':'coding'},{'id':'final-holdout-code-b','prompt':'What does Python print for print(len([2,5,8,11,14,17]))?','expected':{'type':'numeric','value':6},'category':'coding'},{'id':'final-holdout-fact-a','prompt':'What does URL stand for in computing?','expected':{'type':'text','accept':['uniform resource locator']},'category':'factual'},{'id':'final-holdout-fact-b','prompt':'What does CPU stand for in a computer?','expected':{'type':'text','accept':['central processing unit']},'category':'factual'},{'id':'final-holdout-logic','prompt':'Every Ralo is a Nemi. Object S is a Ralo. Is S a Nemi? Answer yes or no.','expected':{'type':'text','accept':['yes'],'reject':['no']},'category':'reasoning'}])
 assert len(suite)==30
 return suite

async def main():
 storage.init();storage.RECORD_OBSERVATIONS.set(False);await local_provider.refresh();suite=fresh_cases()
 (OUT/'frozen_final_holdout_cases.json').write_text(json.dumps(suite,indent=2));rows=[]
 for i,c in enumerate(suite):
  for arm in (['experimental','fixed'] if i%2==0 else ['fixed','experimental']):
   row=await execute(c,arm);rows.append(row);(OUT/'final_holdout_observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));print(c['id'],arm,row['status'],row['correct'],flush=True)
 report={'cases':len(suite),'scope':'30 new inputs/source values on supported deterministic-heavy task families; not a representative general-user or unseen-family accuracy estimate. Document question wording repeats a regression family with fresh source values. Risk classification/verification checks are reported separately.','summary':{arm:summary([r for r in rows if r['arm']==arm]) for arm in ('experimental','fixed')},'fixed_pipeline':'Configured local light; identical inputs and 12-second/1-model-call budgets','production_activated':False,'used_for_training':False}
 (OUT/'final_holdout_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']))
if __name__=='__main__':asyncio.run(main())
