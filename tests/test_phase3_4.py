import json,time,pytest
from backend.app.local_embeddings import scores as actual_embedding_scores
from backend.app import benchmarks,storage
from backend.app.presentation import task_tokens


def test_brief_task_output_is_bounded_but_code_is_not_cut():
 assert task_tokens('Compare both approaches and give a short recovery plan.',1536)==256
 assert task_tokens('Implement a complete function with a short explanation.',1536)==1024


def test_numeric_grading_does_not_accept_input_operand_as_result():
 case={'prompt':'Calculate 2 * 1','expected':{'type':'numeric','value':2}}
 assert not benchmarks.grade(case,{'status':'completed','answer':'2 * 1 = 3'})['correct']
 assert benchmarks.grade(case,{'status':'completed','answer':'2 * 1 = 2'})['correct']


def test_timeout_and_routing_metrics_have_actual_denominators():
 row={'status':'stopped','correct':False,'duration_ms':100,'cost':0,'tokens':0,'model_calls':0,'tool_calls':0,'escalations':0,'termination':'deadline reached','routing_correct':False}
 result=benchmarks.summarize([row,{**row,'status':'completed','correct':True,'termination':'verified','routing_correct':True}])
 assert result['timeout_rate']==.5 and result['failure_rate']==.5
 assert result['routing_correctness']==.5


@pytest.mark.asyncio
async def test_completed_benchmark_resume_does_not_reexecute(monkeypatch):
 from backend.app.execution import Execution
 cases={'name':'test','version':'1','cases':[{'id':'one','category':'math','prompt':'Calculate 12*13','expected':{'type':'numeric','value':156}}]}
 monkeypatch.setattr(benchmarks,'load',lambda _:cases)
 id='resume-smoke';benchmarks.RUNS[id]={'id':id,'rows':[],'status':'running'}
 await benchmarks.run(id,'sandbox','auto',max_seconds=10)
 assert len(benchmarks.RUNS[id]['rows'])==2
 async def forbidden(self):raise AssertionError('Resume repeated a recorded case')
 monkeypatch.setattr(Execution,'run',forbidden)
 await benchmarks.run(id,'sandbox','auto',max_seconds=10)
 assert len(benchmarks.RUNS[id]['rows'])==2 and benchmarks.RUNS[id]['status']=='completed'


def test_learning_rejects_overlapping_partition_prompts():
 from backend.app import learning
 directory=storage.DATA/'router-training/live';directory.mkdir(parents=True,exist_ok=True)
 rows=[{'case_id':str(i),'split':split,'prompt':'Same held-out question'} for i,split in enumerate(['train','validation'])]
 (directory/'collection_v3.json').write_text(json.dumps({'mode':'live','rows':rows}))
 with pytest.raises(ValueError,match='overlap'):learning.fit('live')

@pytest.mark.asyncio
async def test_cloud_queue_wait_respects_deadline(monkeypatch):
 import asyncio
 from backend.app import providers
 model='queue-test-model';lock=asyncio.Lock()
 providers._request_locks[(id(asyncio.get_running_loop()),model)]=lock
 async def forbidden(*args):raise AssertionError('Expired queued call executed')
 monkeypatch.setattr(providers,'_generate',forbidden)
 await lock.acquire()
 try:
  with pytest.raises(providers.ProviderError,match='deadline'):await providers.generate(model,'test',deadline=time.monotonic()+.01)
 finally:lock.release()


def test_cached_retrieval_vectors_need_no_ollama_request(monkeypatch):
 import numpy as np,hashlib
 from backend.app import local_embeddings as e
 row={'digest':'test-digest'};inputs=['search_query: cached','search_document: content']
 monkeypatch.setattr(e,'_MODEL',{'at':time.time(),'row':row})
 monkeypatch.setattr(e,'_CACHE',{row['digest']+hashlib.sha256(t.encode()).hexdigest():np.array([1.,0.]) for t in inputs})
 def forbidden():raise AssertionError('Cache hit requested GPU admission')
 monkeypatch.setattr(e,'sync_slot',forbidden)
 assert actual_embedding_scores('cached',['content'])[0]==[1.]


def test_final_claim_and_requested_variance_are_graded():
 assert benchmarks.grade({'prompt':'Calculate compound interest','expected':{'type':'numeric','value':820}}, {'status':'completed','answer':'CI = 8820 - 8000 = 820\nFinal Answer:\nCompound Interest = 820'})['correct']
 assert benchmarks.grade({'prompt':'Calculate population variance','expected':{'type':'numeric','value':8/3}}, {'status':'completed','answer':'variance population = 2.666667; variance sample = 4'})['correct']
 assert benchmarks.grade({'prompt':'Calculate population variance','expected':{'type':'numeric','value':8/3}}, {'status':'completed','answer':'* **Final Answer:** 2.67'})['correct']


def test_monetary_limit_question_preserves_document_subject():
 from backend.app import evidence
 did=storage.ingest('policy.txt',[(2,'Annual professional certification reimbursement: ₹18,500 per employee.')])
 hits=storage.retrieve('annual certification reimbursement',[did])
 r=evidence.evidence_answer('What is the annual certification reimbursement limit?',hits,[did])
 assert r['found'] and '18,500' in r['answer']
 assert not evidence.evidence_answer('What is the CEO name?',hits,[did])['found']


def test_explicit_result_label_takes_precedence_over_input_numbers():
 case={'prompt':'Convert 2.7 km to m','expected':{'type':'numeric','value':2700}}
 assert benchmarks.grade(case,{'status':'uncertain','answer':'Multiply by 1000.\n**Result:** 2,700 metres'})['correct']


def test_verifier_does_not_reuse_a_failed_role(live_models):
 from backend.app import providers,routing
 storage.set_config('component_checks',{'verifier':{providers.model_id('verifier'):{'ok':False,'category':'timeout'}}})
 model,independent,_=routing.verifier_model(providers.model_id('light'),'live')
 assert model!=providers.model_id('verifier') and independent

@pytest.mark.asyncio
async def test_verifier_subdeadline_retains_answer_and_stops_retries(monkeypatch):
 from backend.app.execution import Execution,NodeFailure
 from backend.app.schemas import Request
 original=Execution._dispatch
 async def dispatch(self,node,out):
  if node.operation=='synthesize':return {'text':'A completed answer.','model':node.model,'finish_reason':'STOP'}
  if node.operation=='verify_model':raise NodeFailure('verification_timeout','Verification time allowance exceeded',node.id)
  return await original(self,node,out)
 monkeypatch.setattr(Execution,'_dispatch',dispatch)
 e=Execution(Request(prompt='Explain TCP and UDP.',mode='sandbox',candidate='llm:advanced+verify'))
 await e.run()
 assert e.trace['status']=='uncertain' and e.trace['answer']=='A completed answer.'
 assert e.trace['escalations']==0 and not e.trace['confidence']['verified']
 assert benchmarks.summarize([{'status':'uncertain','correct':True,'duration_ms':10,'tokens':0,'cost':0,'model_calls':0,'tool_calls':0,'escalations':0,'failure_category':e.trace['error']['category']}])['timeout_rate']==1


def test_standalone_final_quantity_is_not_replaced_by_formula_operands():
 case={'prompt':'Convert 32 Fahrenheit to Celsius.','expected':{'type':'numeric','value':0}}
 assert benchmarks.grade(case,{'status':'uncertain','answer':r'\( (32 - 32) \times \frac{5}{9} \)'+'\n\n0 °C'})['correct']
 assert not benchmarks.grade(case,{'status':'uncertain','answer':'32 °F = 10 °C'})['correct']

@pytest.mark.asyncio
async def test_cancelled_execution_stops_remaining_benchmark_calls(monkeypatch):
 dataset={'version':'cancel-test','cases':[{'id':'one','category':'math','prompt':'Calculate 12*13','expected':{'type':'numeric','value':156}}]}
 monkeypatch.setattr(benchmarks,'load',lambda _:dataset)
 class Cancelled:
  def __init__(self,request):self.trace={'id':'cancelled','status':'cancelled','answer':'','plans':[],'duration_ms':1,'tokens':0,'cost':0,'provider_attempts':0,'tool_calls':0,'escalations':0,'termination':'cancelled'}
  async def run(self):pass
 monkeypatch.setattr(benchmarks,'Execution',Cancelled)
 benchmarks.RUNS['cancel-test']={'id':'cancel-test','rows':[],'status':'running'}
 await benchmarks.run('cancel-test','sandbox','auto',max_seconds=10)
 assert benchmarks.RUNS['cancel-test']['status']=='cancelled'
 assert len(benchmarks.RUNS['cancel-test']['rows'])==1


def test_failed_provider_usage_is_not_reported_as_zero_cost():
 from backend.app.execution import Execution
 from backend.app.schemas import Request
 e=Execution(Request(prompt='A test question'));e.trace['provider_attempts']=1;e._finalise()
 assert e.trace['cost'] is None and 'unavailable usage' in e.trace['cost_status']
