"""Execute supported local-first examples in an isolated database, without any model calls."""
import asyncio,json,os,tempfile
from pathlib import Path


def main():
    os.environ['NEUROROUTE_DATA']=tempfile.mkdtemp(prefix='cognixroute-local-validation-')
    os.environ['NEUROROUTE_DISABLE_BOOTSTRAP']='1'
    # No secrets copied into this isolated configuration file.
    env=Path(os.environ['NEUROROUTE_DATA'])/'validation.env'
    env.write_text('NEUROROUTE_DATA='+os.environ['NEUROROUTE_DATA']+'\n')
    os.environ['NEUROROUTE_ENV_FILE']=str(env)
    from backend.app import storage
    from backend.app.execution import Execution
    from backend.app.schemas import Request,Budget
    storage.init();storage.RECORD_OBSERVATIONS.set(False)
    cases=[('Calculate 27 * 19.','513'),('Calculate sqrt(144) + sin(pi/2).','13'),
           ('Solve 3*x + 4 = 19.','5'),('What is 18% of 250?','45'),
           ('Calculate compound interest on 10000 at 5% for 2 years compounded annually.','1,025'),
           ('Calculate EMI for a loan of 100000 at 12% for 1 year.','8,884.88'),
           ('Calculate the median of 2, 5, 9.','5'),('Convert 5 km to m.','5,000'),
           ('How many days between 2024-02-28 and 2024-03-01?','2 days'),
           ('What day of the week is 2026-12-06?','Sunday'),('Count words: alpha beta gamma','3 words'),
           ('Lowercase: HELLO','hello')]
    async def run():
        rows=[]
        for prompt,expected in cases:
            e=Execution(Request(prompt=prompt,budget=Budget(model_calls=0),provider_mode='HYBRID_FREE'))
            await e.run();t=e.trace
            passed=t['status']=='completed' and t['model_calls']==0 and expected.casefold() in t['answer'].casefold()
            rows.append({'prompt':prompt,'expected_fragment':expected,'passed':passed,'trace':t})
        report={'scope':'Supported functional examples, not general AI accuracy','executed':len(rows),'passed':sum(r['passed'] for r in rows),'rows':rows}
        out=Path(__file__).resolve().parents[1]/'docs/results/local-first-smoke.json'
        out.write_text(json.dumps(report,indent=2));print(f"{report['passed']}/{len(rows)} local-first functional examples passed; model-call budget=0")
        if not all(r['passed'] for r in rows):raise SystemExit(1)
    asyncio.run(run())

if __name__=='__main__':main()
