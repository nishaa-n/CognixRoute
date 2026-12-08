import io,json
import pytest
from fastapi.testclient import TestClient
from backend.app import storage,intent,mathtools,custom_datasets
from backend.app.execution import Execution
from backend.app.schemas import Request,Budget
from backend.app.main import app

async def local(q,**kwargs):
 e=Execution(Request(prompt=q,budget=Budget(model_calls=0),**kwargs));await e.run();return e.trace

@pytest.mark.parametrize('q,value', [('Differentiate 3*x^3+2*x','9*x**2 + 2'),('Integrate 6*x^2','2*x**3'),('Determinant [[2,3],[4,5]]','-2')])
async def test_symbolic_graph_executes_without_provider(q,value):
 t=await local(q);assert t['status']=='completed' and t['model_calls']==0 and t['confidence']['verified'];assert t['answer']
 assert mathtools.run('symbolic',q)['verification']['passed']

@pytest.mark.parametrize('q',['Differentiate __import__("os").system("id")','Integrate x**999999','Inverse [[1,2],[2,4]]','Determinant [[1,2,3],[4,5,6]]'])
def test_symbolic_rejects_unsafe_or_unsupported(q):
 from backend.app.symbolic import compute,Unsupported
 with pytest.raises(Unsupported):compute(q)

def test_simple_editor_infers_evaluation_without_fabricated_reference_labels():
 d=custom_datasets.validate([{'question':'Calculate 19*31','expected_answer':'589'}]);r=d['cases'][0]
 assert d['runnable'] and r['expected']['type']=='numeric' and r['category']=='arithmetic'
 assert r['inferred_capabilities']==['math'] and r['routing_label_origin']=='inferred_not_ground_truth'
 assert r['expected_component']=='' and r['expected_complexity']==''

def test_uploaded_independent_labels_are_preserved():
 d=custom_datasets.validate([{'question':'Calculate 19*31','expected_answer':589,'expected_complexity':'moderate','expected_component':'calculator','required_capabilities':['math']}])['cases'][0]
 assert d['expected_complexity']=='moderate' and d['expected_component']=='calculator' and d['routing_label_origin']=='independent_reference'

async def test_pdf_metadata_is_local_and_readable():
 from reportlab.pdfgen import canvas
 b=io.BytesIO();c=canvas.Canvas(b);c.setTitle('Policy');c.setAuthor('Test author');c.drawString(50,700,'Annual leave is 20 days.');c.save();raw=b.getvalue()
 from backend.app.documents import extract
 pages,meta,mime=extract('policy.pdf',raw);did=storage.ingest('policy.pdf',pages,len(raw),raw,meta,mime)
 t=await local('What is the page count and author metadata?',document_ids=[did])
 assert t['status']=='completed' and t['analysis']['intent']=='metadata' and 'Test author' in t['answer'] and '| Property | Value |' in t['answer'] and t['model_calls']==0

async def test_absence_not_source_verified():
 did=storage.ingest('policy.txt',[(None,'Employees receive 20 days of annual leave.')])
 t=await local('According to this document, who is the CEO?',document_ids=[did]);assert not t['confidence']['verified']

async def test_fifty_executions_and_feedback_persist_and_are_filterable():
 for i in range(50):await local(f'Calculate {i}+17')
 with TestClient(app) as client:
  h=client.get('/api/history?kind=inference').json();assert len(h)==50
  t=h[0]['details'];id=t['id']
  f=client.post(f'/api/runs/{id}/feedback',json={'helpful':True}).json();assert not f['trusted']
  f=client.post(f'/api/runs/{id}/feedback',json={'helpful':False,'corrected_answer':'999999'}).json();assert not f['trusted']
  answer=str(mathtools.run('arithmetic',t['prompt'])['value'])
  f=client.post(f'/api/runs/{id}/feedback',json={'helpful':True,'corrected_answer':answer}).json();assert f['trusted']
  assert len(client.get('/api/history?kind=inference&q=Calculate').json())==50
  client.delete(f'/api/history/inference/{id}');assert len(client.get('/api/history?kind=inference').json())==49
 with storage.db() as c:assert c.execute('SELECT COUNT(*) FROM feedback').fetchone()[0]==3

def test_ten_documents_originals_and_indices_persist_delete():
 with TestClient(app) as c:
  ids=[]
  for i in range(10):
   r=c.post('/api/uploads',files={'file':(f'policy-{i}.txt',f'Policy {i}. Travel allowance is {2300+i} rupees.'.encode(),'text/plain')});assert r.status_code==200;ids.append(r.json()['id'])
  assert len(c.get('/api/documents').json())==10
  for id in ids:
   assert c.get(f'/api/documents/{id}/preview').json()['chunks']
   assert c.get(f'/api/documents/{id}/download').status_code==200
  c.patch(f'/api/documents/{ids[-1]}',json={'name':'renamed-policy.txt'})
  assert c.post(f'/api/documents/{ids[-1]}/reindex').status_code==200
  c.delete(f'/api/documents/{ids[-1]}');assert len(c.get('/api/documents').json())==9
  assert c.get(f'/api/documents/{ids[-1]}/download').status_code==404

def test_binomial_complexity_moderate():
 a=intent.classify('Three independent servers each have a 10% probability of failure. Calculate the probability of at least two failures.')
 assert a['complexity']=='moderate' and a['tools']==['calculator']

def test_empty_audio_rejected_before_provider_and_estimate_uses_duration():
 import wave
 from backend.app.tools import media_tokens
 b=io.BytesIO()
 with wave.open(b,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
 with TestClient(app) as c:assert c.post('/api/uploads',files={'file':('empty.wav',b.getvalue(),'audio/wav')}).status_code==400
 b=io.BytesIO()
 with wave.open(b,'wb') as w:
  w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\x00\x00'*160000)
 estimate=media_tokens({'name':'sample.wav','mime':'audio/wav','payload':b.getvalue()})
 assert 320<=estimate['input_tokens']<=500 # 10s, not hundreds of thousands of byte-derived tokens

def test_request_error_does_not_mark_working_model_unavailable(live_models):
 from backend.app import providers
 m=providers.model_id('light');providers.record_success(m,12,['text'])
 providers.record_failure(m,providers.ProviderError('invalid_request','Invalid uploaded media',m))
 assert providers.model_health(m)['status']=='available'

def test_media_arithmetic_does_not_verify_extraction():
 from backend.app import evidence
 result=evidence.audio_compute({'transcript':'Ask what you can do for your country. Your country needs you.','expression':None},"Count occurrences of the word 'country', and multiply that count by 3.")
 assert result['value']==6 and evidence.verify_audio(result)['passed']
 assert 'not independently verified' in result['markdown']
 with pytest.raises(ValueError):evidence.audio_compute({'transcript':'There are seven tickets','expression':'7+999'},'Add the numbers')

def test_history_clear_requires_confirmation_and_preserves_documents():
 storage.ingest('keep.txt',[(None,'Keep this source document.')])
 with TestClient(app) as c:
  assert c.delete('/api/history').status_code==400
  assert c.delete('/api/history?confirm=true').status_code==200
  assert len(c.get('/api/documents').json())==1

def test_model_generated_source_checks_do_not_claim_semantic_verification():
 e=Execution(Request(prompt='Summarize the selected PDF'))
 e.analysis={'intent':'document_summary'}
 source={'text':'The leave policy allows vacation.','model':'generator'}
 grounded={'source':source,'grounding':{'method':'citation checks','checks':{}}}
 final=e.compose({'sources':grounded})
 assert final['verification_status']=='unverified'
 final=e.compose({'sources':grounded,'verification':{'supported':True,'contradiction':False,'independent':True,'model':'checker'}})
 assert final['verification_status']=='model_verified'

def test_learned_estimates_survive_plan_serialization():
 from backend.app import routing
 req=Request(prompt='Calculate 12*13',budget=Budget(model_calls=0))
 p,_=routing.plan(req,intent.classify(req.prompt))
 assert p.model_dump().get('learned_performance',{}).get('estimated_from')=='validated historical live execution models'
