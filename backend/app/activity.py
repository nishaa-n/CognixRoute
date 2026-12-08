"""Persistent activity index for the existing single-user authenticated workspace."""
import json,time,uuid
from . import storage,custom_datasets
from .auth.context import current_owner

def log(kind,title,details=None):
 with storage.db() as c:c.execute('INSERT INTO activity_events(id,kind,title,created,details,owner_id) VALUES(?,?,?,?,?,?)',(uuid.uuid4().hex,kind,title,time.time(),json.dumps(details or {}),current_owner()))
def list_all(mode='live'):
 rows=[];owner=current_owner()
 with storage.db() as c:
  for r in c.execute("SELECT id,created,payload FROM traces WHERE mode=? AND COALESCE(owner_id,'__local__')=?",(mode,owner)):
   d=json.loads(r['payload']);rows.append({'id':r['id'],'type':'inference','title':d.get('prompt',''),'created':d.get('created') or r['created'],'status':d.get('status'),'model':', '.join(d.get('models_used',[])),'details':d})
  for r in c.execute('SELECT id,payload FROM benchmarks WHERE mode=?',(mode,)):
   d=json.loads(r['payload'])
   if d.get('owner',storage.config('benchmark_legacy_owner'))!=custom_datasets.owner():continue
   rows.append({'id':r['id'],'type':'benchmark','title':d.get('dataset_name') or d.get('dataset','Benchmark'),'created':d.get('created'),'status':d.get('status'),'details':d})
  for r in c.execute("SELECT * FROM activity_events WHERE COALESCE(owner_id,'__local__')=? ORDER BY created DESC",(owner,)):
   rows.append({'id':r['id'],'type':r['kind'],'title':r['title'],'created':r['created'],'status':'recorded','details':json.loads(r['details'])})
 return rows
