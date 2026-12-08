"""Actual paired regression after repairs; no production database or training writes."""
from benchmark_colab_experiment import *
async def main():
 storage.init();storage.RECORD_OBSERVATIONS.set(False);await local_provider.refresh()
 original=Path('/Users/nisha/Documents/Codex/2026-12-05/g/outputs/CognixRoute_Colab_Integration/frozen_followup_cases.json')
 suite=json.loads(original.read_text());rows=[]
 for i,c in enumerate(suite):
  for arm in (['experimental','fixed'] if i%2==0 else ['fixed','experimental']):
   row=await execute(c,arm);rows.append(row);(OUT/'repaired_regression_observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));print(c['id'],arm,row['status'],row['correct'],flush=True)
 report={'kind':'Development regression on previously observed failures, not independent unseen accuracy','cases':len(suite),'summary':{arm:summary([r for r in rows if r['arm']==arm]) for arm in ('experimental','fixed')},'production_activated':False}
 (OUT/'repaired_regression_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']))
if __name__=='__main__':asyncio.run(main())
