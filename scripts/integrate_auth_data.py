"""One-time, additive auth/workspace transfer; back up the database before use."""
import argparse,json,sqlite3,shutil
from pathlib import Path
from backend.app import storage
from backend.app.auth.service import ensure_tables

def merge(source_path,legacy_email):
 storage.init();ensure_tables()
 if storage.config("auth_transfer_completed"):return {"already_completed":True}
 source=sqlite3.connect('file:'+str(Path(source_path).resolve())+'?mode=ro',uri=True);source.row_factory=sqlite3.Row
 report={}
 with storage.db() as dest:
  tables={row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
  for table in ('auth_users','auth_sessions','traces','documents','attachments','activity_events','benchmark_datasets'):
   if table not in tables:continue
   target_cols={row[1] for row in dest.execute(f'PRAGMA table_info({table})')}
   if not target_cols:continue
   added=0
   for row in source.execute('SELECT * FROM '+table):
    data=dict(row)
    if table not in ('auth_users','auth_sessions') and data.get('owner_id',data.get('owner','__local__'))=='__local__':continue
    cols=[k for k in data if k in target_cols]
    cur=dest.execute(f"INSERT OR IGNORE INTO {table}({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",[data[k] for k in cols]);added+=cur.rowcount
   report[table]=added
  if 'document_files' in tables:
   for row in source.execute('SELECT * FROM document_files'):
    if dest.execute('SELECT 1 FROM documents WHERE id=?',(row['id'],)).fetchone():
     dest.execute('INSERT OR IGNORE INTO document_files(id,mime,raw,metadata) VALUES(?,?,?,?)',tuple(row))
  user=dest.execute('SELECT id FROM auth_users WHERE lower(email)=?',(legacy_email.strip().lower(),)).fetchone()
  if not user:raise ValueError('Legacy owner must already have a transferred authentication account')
  owner=user['id']
  for row in source.execute("SELECT key,value FROM config WHERE key LIKE 'settings:user:%' OR key LIKE 'provider_mode:user:%'"):
   dest.execute('INSERT OR IGNORE INTO config(key,value) VALUES(?,?)',tuple(row))
  for table in ('traces','documents','attachments','activity_events','observations_v2'):
   cur=dest.execute(f"UPDATE {table} SET owner_id=? WHERE owner_id='__local__'",(owner,));report['legacy_'+table]=cur.rowcount
  for row in dest.execute('SELECT id,payload FROM benchmarks').fetchall():
   payload=json.loads(row['payload']);payload['owner']=owner
   dest.execute('UPDATE benchmarks SET payload=? WHERE id=?',(json.dumps(payload),row['id']))
  # Existing Codex custom datasets belong to the explicitly identified legacy owner.
  if dest.execute("SELECT 1 FROM sqlite_master WHERE name='benchmark_datasets'").fetchone():
   dest.execute('UPDATE benchmark_datasets SET owner=? WHERE owner NOT IN (SELECT id FROM auth_users)',(owner,))
  rows=dest.execute('SELECT key,value FROM config').fetchall()
  for row in rows:
   k=row['key']
   if k in ('settings','provider_mode'):
    dest.execute('INSERT OR IGNORE INTO config VALUES(?,?)',(k+':user:'+owner,row['value']))
   elif k.startswith(('router_policy','collection:','confidence_calibration:','provider_calibration:','routing_evaluation:','policy_history:')):
    dest.execute('INSERT OR IGNORE INTO config VALUES(?,?)',('user:'+owner+':'+k,row['value']))
  dest.execute('INSERT OR REPLACE INTO config VALUES(?,?)',('auth_transfer_completed',json.dumps({'source':'auth-only transfer','counts':report})))
 source.close()
 original=storage.DATA/'router-training';target=storage.DATA/'workspaces'/owner/'router-training'
 if original.exists() and not target.exists():shutil.copytree(original,target)
 return report

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--legacy-email',required=True);args=parser.parse_args()
 print(json.dumps(merge(args.source,args.legacy_email),indent=2))
