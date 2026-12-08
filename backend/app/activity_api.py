import datetime,json
from fastapi import APIRouter,HTTPException
from . import storage,activity,custom_datasets
from .auth.context import current_owner
router=APIRouter(prefix='/api')
@router.get('/history')
def history(mode:str='live',q:str='',kind:str='all',after:str='',before:str='',order:str='newest',status:str='',model:str=''):
 if mode not in ('live','sandbox'):raise HTTPException(422,'Invalid mode')
 def stamp(value):
  if isinstance(value,(int,float)):return datetime.datetime.fromtimestamp(value,datetime.timezone.utc).isoformat()
  return str(value or '').replace(' ','T')
 rows=activity.list_all(mode)
 for r in rows:r['created']=stamp(r['created'])
 return sorted([r for r in rows if (kind=='all' or r['type']==kind) and q.casefold() in (r['title']+' '+r['id']).casefold() and (not after or r['created'][:10]>=after) and (not before or r['created'][:10]<=before) and (not status or r.get('status')==status) and (not model or model.casefold() in r.get('model','').casefold())],key=lambda r:r['created'],reverse=order!='oldest')
@router.delete('/history/{kind}/{id}')
def delete(kind:str,id:str):
 owner=current_owner()
 with storage.db() as c:
  if kind=='inference':c.execute("DELETE FROM traces WHERE id=? AND COALESCE(owner_id,'__local__')=?",(id,owner))
  elif kind=='benchmark':
   row=c.execute('SELECT payload FROM benchmarks WHERE id=?',(id,)).fetchone()
   if row and json.loads(row[0]).get('owner',storage.config('benchmark_legacy_owner'))==custom_datasets.owner():c.execute('DELETE FROM benchmarks WHERE id=?',(id,))
  else:c.execute("DELETE FROM activity_events WHERE id=? AND kind=? AND COALESCE(owner_id,'__local__')=?",(id,kind,owner))
 return {'ok':True,'note':'History record removed; source documents and deployed checkpoints are preserved.'}

@router.delete('/history')
def clear_history(mode:str='live',confirm:bool=False):
 if not confirm:raise HTTPException(400,'Explicit confirmation is required')
 if mode not in ('live','sandbox'):raise HTTPException(422,'Invalid mode')
 owner=current_owner()
 with storage.db() as c:
  c.execute("DELETE FROM traces WHERE mode=? AND COALESCE(owner_id,'__local__')=?",(mode,owner))
  for row in c.execute('SELECT id,payload FROM benchmarks WHERE mode=?',(mode,)).fetchall():
   if json.loads(row['payload']).get('owner',storage.config('benchmark_legacy_owner'))==custom_datasets.owner():c.execute('DELETE FROM benchmarks WHERE id=?',(row['id'],))
  c.execute("DELETE FROM activity_events WHERE COALESCE(owner_id,'__local__')=?",(owner,))
 return {'ok':True,'note':'Activity records removed. Source files, feedback observations and deployed models are preserved.'}
