"""Real guest cookie sessions and Sandbox authorization; no cloud calls."""
import time
import pytest
from backend.app import storage
from backend.app.auth import service

@pytest.fixture(autouse=True)
def guest_auth(clean,monkeypatch):
 monkeypatch.delenv("NEUROROUTE_ACCESS_TOKEN",raising=False)
 service.ensure_tables()
 with storage.db() as c:
  c.execute("DELETE FROM auth_sessions");c.execute("DELETE FROM auth_users")

from fastapi.testclient import TestClient
from backend.app.main import app

def test_demo_session_sandbox_live_denial_and_ownership():
 with TestClient(app) as first,TestClient(app) as second:
  assert first.get('/api/runs?mode=sandbox').status_code==401
  r=first.post('/api/auth/demo');assert r.status_code==200,r.text
  assert 'httponly' in r.headers['set-cookie'].lower()
  user=r.json()['user'];assert user['is_guest'] and user['provider']=='demo'
  assert first.get('/api/auth/me').json()['user']['is_guest']
  assert first.post('/api/auth/demo').json()['user']['id']==user['id']
  assert first.post('/api/runs',json={'prompt':'Calculate 12*13','mode':'live'}).status_code==403
  assert first.post('/api/runs',json={'prompt':'Calculate 12*13'}).status_code==403
  assert first.post('/api/benchmarks',json={'mode':'live'}).status_code==403
  assert first.post('/api/learning/fit?mode=sandbox').status_code==403
  assert first.post('/api/connections/calculator?mode=live').status_code==403
  r=first.post('/api/runs',json={'prompt':'Calculate 12*13','mode':'sandbox'});assert r.status_code==202,r.text
  rid=r.json()['id']
  for _ in range(100):
   trace=first.get('/api/runs/'+rid).json()
   if trace['status'] not in ('queued','running'):break
   time.sleep(.01)
  assert '156' in trace['answer'] and trace['mode']=='sandbox' and trace['provider_attempts']==0
  other=second.post('/api/auth/demo').json()['user'];assert other['id']!=user['id']
  assert second.get('/api/runs/'+rid).status_code==404
  assert second.get('/api/runs?mode=sandbox').json()==[]
  first.post('/api/auth/logout');assert first.get('/api/runs?mode=sandbox').status_code==401


def test_demo_cannot_replace_registered_session():
 with TestClient(app) as c:
  r=c.post('/api/auth/register',json={'full_name':'Demo isolation test','email':'demo-isolation@example.test','password':'Test-Password-08234','remember_me':True});assert r.status_code==201
  uid=r.json()['user']['id'];assert c.post('/api/auth/demo').status_code==409
  assert c.get('/api/auth/me').json()['user']['id']==uid
