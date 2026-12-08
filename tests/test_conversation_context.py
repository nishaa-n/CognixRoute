"""Focused conversation propagation and persisted-owner regression checks."""
import time
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app import storage
from backend.app.auth.context import set_current_owner,reset_current_owner

def ask(c,prompt,conversation='conversation-test',**extra):
 r=c.post('/api/runs',json={'prompt':prompt,'conversation_id':conversation,'mode':'live','budget':{'model_calls':0},**extra});assert r.status_code==202,r.text
 for _ in range(150):
  t=c.get('/api/runs/'+r.json()['id']).json()
  if t['status'] not in ('queued','running','starting'):return t
  time.sleep(.01)
 raise AssertionError('Execution did not finish')

def test_names_and_multiply_followups_use_persisted_history():
 with TestClient(app) as c:
  first=ask(c,'My name is Alex');assert first['status']=='completed'
  second=ask(c,'What is my name?');assert second['answer']=='Your name is Alex.'
  third=ask(c,'Calculate 25 × 4');assert third['status']=='completed' and '100' in third['answer']
  fourth=ask(c,'Multiply that result by 3.');assert fourth['status']=='completed' and '300' in fourth['answer']
  assert fourth['conversation']['resolved_prompt']=='Calculate (100) * (3)'
  assert fourth['conversation']['turns_used']==6 and fourth['provider_attempts']==0
 # Fresh client (browser refresh equivalent API load) can retrieve stored turns, not process-only UI state.
 with TestClient(app) as c:
  rows=c.get('/api/runs?mode=live').json();assert len([r for r in rows if r['conversation_id']=='conversation-test'])==4
  assert ask(c,'What is my name?')['answer']=='Your name is Alex.'


def test_conversation_ids_do_not_cross_owner_or_mode():
 with TestClient(app) as c:ask(c,'My name is Alex')
 token=set_current_owner('other-user')
 try:assert not storage.traces('live')
 finally:reset_current_owner(token)
 from backend.app.execution import Execution
 from backend.app.schemas import Request
 e=Execution(Request(prompt='What is my name?',conversation_id='different'));assert e._conversation_context()['answer'] is None
 with TestClient(app) as c:
  t=ask(c,'What is my name?',mode='sandbox');assert t['answer']!='Your name is Alex.'
