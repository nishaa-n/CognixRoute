"""Read-only learning snapshots and persisted operation telemetry. No provider calls."""
import asyncio,json,time,uuid,hashlib
from contextlib import contextmanager
from . import storage,intent,learning
from .auth.context import current_owner
BOOT=uuid.uuid4().hex
STEPS=('collect','fit','evaluate','activate','calibrate')
PROFILES=('HYBRID_FREE','LOCAL_ONLY','GEMINI_ONLY')

def key(mode,profile,step):return f'learning_monitor:{current_owner()}:{mode}:{profile}:{step}'
def write(mode,profile,step,**fields):
 row={**(storage.config(key(mode,profile,step),{}) or {}),**fields,'mode':mode,'provider_mode':profile,'step':step,'boot':BOOT,'updated_at':time.time()}
 storage.set_config(key(mode,profile,step),row)
 return row

def start(mode,profile,step):return write(mode,profile,step,status='Running',started_at=time.time(),finished_at=None,done=None,total=None,reason=None)
def progress(mode,profile,step,done,total):write(mode,profile,step,status='Running',done=done,total=total)
def finish(mode,profile,step,result=None):
 blocked=isinstance(result,dict) and (result.get('partial') is True or result.get('policy_not_worse') is False or result.get('validated') is False or result.get('status') in ('insufficient_data','unavailable','not_calibrated','rejected_worse_than_raw','not_validated','rejected'))
 return write(mode,profile,step,status='Blocked' if blocked else 'Completed',reason=(result.get('reason') or 'Operation did not pass independent validation or collection is incomplete.') if blocked else None,finished_at=time.time())
def fail(mode,profile,step,error,blocked=False):return write(mode,profile,step,status='Blocked' if blocked else 'Failed',reason=storage.redact(str(error))[:300],finished_at=time.time())
@contextmanager
def track(mode,profile,step):
 start(mode,profile,step)
 try:yield
 except ValueError as error:
  fail(mode,profile,step,error,True);raise
 except Exception as error:
  fail(mode,profile,step,error);raise


def controls(state,mode,profile):
 candidate=state.get('candidate')
 if candidate and candidate.get('provider_mode','HYBRID_FREE')!=profile:candidate=None
 active=state.get('active')
 if active and active.get('provider_mode','HYBRID_FREE')!=profile:active=None
 jobs={step:storage.config(key(mode,profile,step),{}) or {} for step in STEPS}
 for row in jobs.values():
  if row.get('status')=='Running' and row.get('boot')!=BOOT:row.update(status='Blocked',reason='Backend restarted before this operation completed; retry explicitly.')
 running=next((name for name,row in jobs.items() if row.get('status')=='Running'),None)
 collection=state.get('collection') or {}
 same_collection=collection.get('provider_mode','HYBRID_FREE')==profile
 reasons={
 'collect':None,
 'fit':None if state.get('can_train') and same_collection else 'Collect enough graded training observations for this provider profile.',
 'evaluate':None if candidate else 'Train a candidate for this provider profile first.',
 'activate':None if candidate and candidate.get('validated') and candidate.get('heldout',{}).get('policy_not_worse') else 'Validation and held-out evaluation must pass before activation.',
 'calibrate':None if state.get('can_calibrate') else (state.get('calibration_readiness') or {}).get('reason','More independent graded outcomes are required.'),
 }
 result={}
 for step in STEPS:
  row=dict(jobs[step])
  state_name=row.get('status')
  reason=reasons[step]
  if running and step!=running:reason='Another learning operation is running.'
  if state_name not in ('Running','Failed','Blocked','Completed') and reason:
   state_name='Blocked';row['reason']=reason
  elif not state_name:
   state_name='Completed' if (step=='fit' and candidate or step=='evaluate' and candidate and candidate.get('heldout') or step=='activate' and active) else 'Pending'
  if state_name=='Completed' and step in ('fit','evaluate','activate','calibrate'):
   valid={'fit':bool(candidate),'evaluate':bool(candidate and candidate.get('heldout') and candidate.get('heldout',{}).get('policy_not_worse')),'activate':bool(active and candidate and active.get('trained')==candidate.get('trained') and active.get('validated') and active.get('heldout',{}).get('policy_not_worse')),'calibrate':bool((state.get('calibration') or {}).get('deployment_eligible') and (state.get('calibration_readiness') or {}).get('can_reuse') and state['calibration'].get('artifact_sha256')==(state['calibration_readiness'].get('artifact') or {}).get('artifact_sha256'))}[step]
   if not valid:state_name='Blocked';row['reason']=reason or 'Persisted completion has no compatible validated artifact.'
  row.update(status=state_name,enabled=not reason and not running)
  if step==running:row['enabled']=False
  done,total=row.get('done'),row.get('total')
  row['progress_percent']=round(100*done/total,1) if isinstance(done,(int,float)) and isinstance(total,(int,float)) and total>0 and 0<=done<=total else None
  result[step]=row
 return result


def snapshot(mode,profile):
 state=learning.status(mode,profile)
 from .experimental_routing import status as experimental_status
 state={**state,"offline_candidate":experimental_status()}
 path=storage.workspace_data() / 'router-training' / mode / 'collection_v3.json'
 if path.exists():
  try:
   collection=json.loads(path.read_text())
   state={**state,'collection':{**(state.get('collection') or {}),'provider_mode':collection.get('provider_mode','HYBRID_FREE')}}
  except (ValueError,OSError):pass
 if mode!='live':state={**state,'provider_calibration':{}}
 for field in ("candidate","active"):
  if state.get(field) and state[field].get("provider_mode","HYBRID_FREE")!=profile:state[field]=None
 model=intent.model_info()
 # model_info only supplies evaluation reports whose dataset hash matches the loaded model.
 report=model.get('evaluation_report',{})
 measured=report.get('heldout_test') or report.get('final')
 if isinstance(measured,dict) and 'accuracy' in measured:model={**model,'heldout':measured}
 providers=state.get('provider_calibration',{}) if mode=='live' else {}
 selected=providers.get(profile)
 return {'mode':mode,'provider_mode':profile,'model':model,'routing':state,'steps':controls(state,mode,profile),
  'local_calibration':providers.get('LOCAL_ONLY'),'selected_calibration':selected,
  'calibration_reason':(selected or {}).get('reason') or (selected or {}).get('limitations') or ('Live provider calibration is not applied to Sandbox runs.' if mode!='live' else 'No validated calibration is available for the selected provider profile.')}


async def events(mode,profile,connected=lambda:True):
 previous=None;last_heartbeat=0
 while connected():
  payload=await asyncio.to_thread(snapshot,mode,profile)
  encoded=json.dumps(payload,default=str,separators=(',',':'))
  digest=hashlib.sha256(encoded.encode()).hexdigest()
  if digest!=previous:
   yield 'event: snapshot\ndata: '+encoded+'\n\n';previous=digest
  elif time.monotonic()-last_heartbeat>=10:yield 'event: heartbeat\ndata: '+json.dumps({'at':time.time()})+'\n\n'
  last_heartbeat=time.monotonic() if time.monotonic()-last_heartbeat>=10 else last_heartbeat
  await asyncio.sleep(2)
