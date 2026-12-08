"""Feedback is untrusted until an independent local computation validates it."""
import json,time,uuid,math
from fastapi import APIRouter,HTTPException
from pydantic import BaseModel,Field
from . import storage,intent,mathtools,units,benchmarks
router=APIRouter(prefix='/api')
class Feedback(BaseModel):
 helpful:bool
 corrected_answer:str=Field('',max_length=16000)
@router.post('/runs/{id}/feedback')
def submit(id:str,body:Feedback):
 t=storage.trace(id)
 if not t:raise HTTPException(404,'Execution not found')
 trusted=False;reason='Opinion recorded only; it is not a factual correctness label.';correct=None
 # Benchmark executions must remain isolated from adaptive training.
 if t.get('baseline') or t.get('benchmark_case') or t.get('evaluation_only') or t.get('routing_mode') == 'experimental':
  reason='Evaluation executions are excluded from feedback training.'
 elif body.corrected_answer and t.get('mode')=='live' and not t.get('document_ids') and not t.get('attachment_ids'):
  d=intent.deterministic_intent(t['prompt'])
  if d:
   try:
    r=units.run(t['prompt']) if d[1]=='unit_conversion' else mathtools.run(d[1],t['prompt'])
    if d[1]=='unit_conversion':r['verification']=units.verify(r)
    value=r.get('value')
    if isinstance(value,(int,float)) and r.get('verification',{}).get('passed'):
     case={'expected':{'type':'numeric','value':value,'tolerance':1e-8}}
     reference=benchmarks.grade(case,{'answer':body.corrected_answer,'status':'completed'})
     if reference['correct']:
      trusted=True;correct=int(bool(benchmarks.grade(case,t)['correct']));reason='Correction agrees with an independently recomputed and verified local result. Eligible only for training, never final evaluation.'
     else:reason='Correction disagrees with independently verified computation; excluded from training.'
   except (ValueError,KeyError,TypeError,ArithmeticError):reason='Independent validation was unavailable; feedback remains untrusted.'
 fid=uuid.uuid4().hex
 data={'id':fid,'trace_id':id,'mode':t.get('mode'),'created':time.time(),'helpful':body.helpful,'corrected_answer':storage.redact(body.corrected_answer),'trusted':trusted,'correct':correct,'reason':reason}
 with storage.db() as c:c.execute('INSERT INTO feedback VALUES(?,?,?)',(fid,id,json.dumps(data)))
 return data
