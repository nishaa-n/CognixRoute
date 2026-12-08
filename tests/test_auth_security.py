"""Real local auth/session and authorization tests; no external identity is fabricated."""
import hashlib,time
from urllib.parse import urlparse,parse_qs
import pytest
from fastapi.testclient import TestClient
from backend.app import storage,custom_datasets
from backend.app.auth import service
from backend.app.auth.context import set_current_owner,reset_current_owner
from backend.app.main import app

@pytest.fixture(autouse=True)
def auth_tables():
 service.ensure_tables()
 with storage.db() as c:
  c.execute('DELETE FROM auth_sessions');c.execute('DELETE FROM auth_users')

def register(c,email):
 r=c.post('/api/auth/register',json={'full_name':'Integration Test','email':email,'password':'test-password-98465','remember_me':True})
 assert r.status_code==201
 return r

def test_cookie_only_protected_routes_and_revocation():
 with TestClient(app) as c:
  for url in ['/api/runs','/api/settings','/api/registry','/api/custom-datasets','/api/learning/status']:
   assert c.get(url).status_code==401
  r=register(c,'session@example.com');token=c.cookies['cr_session']
  assert 'token' not in r.json()
  cookie=r.headers['set-cookie'].lower()
  assert 'httponly' in cookie and 'samesite=lax' in cookie and 'max-age=' in cookie
  with storage.db() as db:
   stored=db.execute('SELECT token_hash FROM auth_sessions').fetchone()[0]
   assert stored==hashlib.sha256(token.encode()).hexdigest() and token not in stored
  assert c.get('/api/settings').status_code==200
  assert c.post('/api/auth/logout').status_code==200
  assert c.get('/api/settings',headers={'Cookie':'cr_session='+token}).status_code==401
  assert c.get('/api/settings',headers={'Authorization':'Bearer '+token}).status_code==401

def test_expiration_and_browser_reopen():
 with TestClient(app) as c:
  register(c,'restart@example.com');cookie=c.cookies['cr_session']
  c.cookies.clear()
  assert c.get('/api/auth/me').status_code==401
  c.cookies.set('cr_session',cookie)
  assert c.get('/api/auth/me').status_code==200
  with storage.db() as db:db.execute('UPDATE auth_sessions SET expires_at=?',(time.time()-1,))
  assert c.get('/api/auth/me').status_code==401

def test_csrf_and_origin_checks():
 with TestClient(app) as c:
  register(c,'csrf@example.com')
  assert c.patch('/api/settings',json={'theme':'light'},headers={'Origin':'https://evil.example'}).status_code==403
  assert c.patch('/api/settings',json={'theme':'light'},headers={'Origin':'http://localhost:9999'}).status_code==403
  assert c.patch('/api/settings',json={'theme':'light'},headers={'Origin':'http://127.0.0.1:5173'}).status_code==200

def test_google_state_pkce_and_unverified_email_link_guard(monkeypatch):
 monkeypatch.setenv('GOOGLE_OAUTH_CLIENT_ID','offline-client')
 monkeypatch.setenv('GOOGLE_OAUTH_CLIENT_SECRET','offline-secret')
 with TestClient(app) as c:
  r=c.get('/api/auth/google/login?origin=http://127.0.0.1:5173',follow_redirects=False)
  q=parse_qs(urlparse(r.headers['location']).query)
  assert q['code_challenge_method']==['S256']
  assert q['code_challenge'][0]==__import__('base64').urlsafe_b64encode(hashlib.sha256(c.cookies['cr_oauth_pkce'].encode()).digest()).decode().rstrip('=')
  assert c.cookies['cr_oauth_pkce'] not in r.headers['location']
  r=c.get('/api/auth/google/callback?code=not-used&state=tampered',follow_redirects=False)
  assert r.status_code==302 and 'auth_error=' in r.headers['location']
  user=register(c,'link@example.com').json()['user'];c.post('/api/auth/logout')
  with pytest.raises(service.AuthError):service.upsert_google_user('verified-sub','link@example.com','Name')
  linked=service.upsert_google_user('verified-sub','link@example.com','Name',authenticated_user_id=user['id'])
  assert linked['id']==user['id']

def test_private_benchmarks_learning_files_and_history():
 with TestClient(app) as c:
  a=register(c,'owner-a@example.com').json()['user'];cookie_a=c.cookies['cr_session']
  owner_a=set_current_owner(a['id'])
  try:
   storage.observe(mode='live',intent_group='numerical',route_family='tool',outcome='verified')
   path_a=storage.workspace_data()
   d=custom_datasets.save('Private cases',[{'question':'Calculate 2*3','expected_answer':6}])
   state={'id':'private-bench','mode':'live','owner':custom_datasets.owner(),'rows':[]}
   import json
   with storage.db() as db:db.execute('INSERT INTO benchmarks VALUES(?,?,?)',('private-bench','live',json.dumps(state)))
  finally:reset_current_owner(owner_a)
  register(c,'owner-b@example.com')
  assert c.get('/api/learning/observations').json()==[]
  assert c.get('/api/custom-datasets/'+d['id']).status_code==404
  assert c.get('/api/benchmarks/private-bench').status_code==404
  c.delete('/api/history/benchmark/private-bench')
  c.delete('/api/history?mode=live&confirm=true')
  assert c.get('/api/history').json()==[]
  c.cookies.clear()
  c.cookies.set('cr_session',cookie_a)
  assert len(c.get('/api/learning/observations').json())==1
  assert c.get('/api/benchmarks/private-bench').status_code==200
  owner_a=set_current_owner(a['id'])
  try:assert storage.workspace_data()==path_a
  finally:reset_current_owner(owner_a)


def test_oauth_configuration_added_after_startup_is_detected(tmp_path,monkeypatch):
 path=tmp_path/"oauth.env";path.write_text("")
 monkeypatch.setenv("NEUROROUTE_ENV_FILE",str(path))
 monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID",raising=False)
 monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_SECRET",raising=False)
 assert not service.google_oauth_status()['configured']
 path.write_text("GOOGLE_OAUTH_CLIENT_ID=offline-test-client\nGOOGLE_OAUTH_CLIENT_SECRET=offline-test-secret\n")
 status=service.google_oauth_status()
 assert status['configured']
 assert 'offline-test-secret' not in str(status)
 path.write_text("GOOGLE_OAUTH_CLIENT_ID=offline-updated-client\nGOOGLE_OAUTH_CLIENT_SECRET=offline-updated-secret\n")
 assert service.google_oauth_config()['client_id']=='offline-updated-client'
