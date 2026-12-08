import asyncio
import io
import json
from unittest.mock import AsyncMock
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from backend.app import custom_datasets as datasets, storage, benchmarks, currency
from backend.app.main import app

ROWS=[{'question':'Calculate 23*19','expected_answer':437,'category':'arithmetic','evaluation_criteria':'numeric'}]

@pytest.mark.parametrize('name,payload',[
 ('cases.json',json.dumps(ROWS).encode()),
 ('cases.jsonl',json.dumps(ROWS[0]).encode()),
 ('cases.csv',b'Question,Expected Answer,Category,Evaluation Criteria\nCalculate 23*19,437,arithmetic,numeric\n'),
])
def test_structured_parsers(name,payload):
    result=datasets.parse(name,payload)
    assert result['runnable'] and result['total']==1
    assert result['cases'][0]['expected']=={'type':'numeric','value':437.0,'tolerance':.01}


def test_xlsx_actual_parser():
    book=Workbook();sheet=book.active
    sheet.append(['Question','Expected Answer','Category','Evaluation Criteria'])
    sheet.append(['Calculate 23*19',437,'arithmetic','numeric'])
    data=io.BytesIO();book.save(data)
    assert datasets.parse('cases.xlsx',data.getvalue())['runnable']


def test_validation_and_owner_isolation():
    bad=datasets.validate([{'question':'same'},{'question':'same','expected_answer':'answer'}])
    assert bad['invalid']==2 and not bad['runnable']
    item=datasets.save('Private dataset',ROWS,namespace='alice')
    assert datasets.read(item['id'],'alice')['name']=='Private dataset'
    assert datasets.list_all('bob')==[]
    with pytest.raises(ValueError):datasets.read(item['id'],'bob')
    with pytest.raises(ValueError):datasets.delete(item['id'],'bob')
    renamed=datasets.save('Renamed',ROWS,dataset_id=item['id'],namespace='alice')
    assert renamed['name']=='Renamed'
    datasets.delete(item['id'],'alice')
    assert not datasets.list_all('alice')


def test_invalid_expectations_and_missing_reference():
    checked=datasets.validate([{'question':'q','expected_answer':2,'evaluation_criteria':'unknown'}])
    assert checked['invalid']==1
    assert not datasets.validate(ROWS,['not-a-document'])['runnable']
    with pytest.raises(ValueError):datasets.parse('malformed.json',b'{bad')
    with pytest.raises(ValueError):datasets.parse('cases.exe',b'bytes')


def test_reference_api_and_preview():
    with TestClient(app) as client:
        ref=client.post('/api/custom-datasets/references',files={'file':('reference.txt',b'Annual leave is 31 days.','text/plain')})
        assert ref.status_code==200
        body={'name':'Employee handbook','cases':[{'question':'How many annual leave days?','expected_answer':31,'evaluation_criteria':'numeric'}],'reference_ids':[ref.json()['id']]}
        saved=client.post('/api/custom-datasets',json=body)
        assert saved.status_code==200 and saved.json()['validation']['runnable']
        assert len(storage.document_ids())==1  # Dataset questions/answers were not indexed.
        assert client.get('/api/custom-datasets/template/csv').status_code==200
        assert client.get('/api/custom-datasets/template/json').json()[0]['question']
        body['cases']=[{'question':'bad','expected_answer':''}]
        draft=client.post('/api/custom-datasets',json=body).json()
        refused=client.post('/api/benchmarks',json={'dataset':draft['id'],'mode':'sandbox'})
        assert refused.status_code==400


async def test_paired_inputs_ground_truth_isolation_and_no_training(monkeypatch):
    document=storage.ingest('context.txt',[(None,'Reference material.')])
    saved=datasets.save('Paired',ROWS,[document])
    seen=[]
    class CheckedExecution:
        def __init__(self,request):
            seen.append(request.model_dump())
            assert '437' not in request.prompt
            assert not storage.RECORD_OBSERVATIONS.get()
            self.cancelled=False
            self.trace={'id':str(len(seen)),'status':'completed','answer':'437','plans':[{'id':'checked-test-route'}],
                        'duration_ms':10,'tokens':12,'cost':.0001,'provider_attempts':0,'tool_calls':1,'escalations':0,'verification':{'status':'deterministically_verified'},'confidence':{'score':.5},'termination':'test'}
        async def run(self):pass
    monkeypatch.setattr(benchmarks,'Execution',CheckedExecution)
    run_id='unit-paired';benchmarks.RUNS[run_id]={'id':run_id,'mode':'live','status':'running'}
    await benchmarks.run(run_id,'live','auto',saved['id'],max_total_cost_usd=.01,max_seconds=20,fx={'rate':90,'date':'2026-01-01'})
    assert len(seen)==2
    assert seen[0]['prompt']==seen[1]['prompt']
    assert seen[0]['document_ids']==seen[1]['document_ids']==[document]
    assert seen[0]['budget']==seen[1]['budget']
    assert seen[0]['baseline'] is False and seen[1]['baseline']=='fixed_medium'
    assert benchmarks.RUNS[run_id]['summary']['adaptive']['task_success_rate']==1
    assert benchmarks.RUNS[run_id]['exchange_rate']['rate']==90
    assert storage.RECORD_OBSERVATIONS.get()  # Context restored after the run.


async def test_actual_custom_sandbox_execution_never_records_learning():
    saved=datasets.save('Real pipeline fixture',ROWS)
    run_id='sandbox-custom';benchmarks.RUNS[run_id]={'id':run_id,'mode':'sandbox','status':'running'}
    before=len(storage.observations('sandbox'))
    await benchmarks.run(run_id,'sandbox','auto',saved['id'])
    result=benchmarks.RUNS[run_id]
    assert result['status']=='completed' and len(result['rows'])==2
    assert result['rows'][0]['correct']  # Genuine local calculator.
    assert 'SANDBOX' in result['note']  # Fixed sandbox fixture is never represented as live model quality.
    assert len(storage.observations('sandbox'))==before


def test_numeric_grading_handles_renderable_latex_without_counting_inputs():
    case={'expected':{'type':'numeric','value':437,'tolerance':.000001}}
    trace={'status':'completed','answer':r'\[ 23 \times 19 = 437 \]'}
    assert benchmarks.grade(case,trace)['correct']
    assert not benchmarks.grade({'expected':{'type':'numeric','value':23,'tolerance':.001}},trace)['correct']


def test_malformed_rubrics_and_removed_sources_are_not_runnable():
    invalid=datasets.validate([{'question':'q','expected_answer':{'type':'rubric','groups':[['test']],'min_groups':'all'}}])
    assert not invalid['runnable']
    ref=storage.ingest('reference.txt',[(None,'A genuine source.')])
    saved=datasets.save('Sources',ROWS,[ref])
    assert saved['validation']['runnable']
    storage.delete_document(ref)
    assert not datasets.read(saved['id'])['validation']['runnable']


def test_cost_precision_and_currency_do_not_change_comparison_percentages():
    base={'case_id':'x','status':'completed','correct':True,'duration_ms':1,'tokens':1,'model_calls':1,'tool_calls':0,'escalations':0,'verification':'heuristic'}
    rows=[{**base,'arm':'adaptive','cost':1e-12},{**base,'arm':'fixed','cost':2e-12}]
    summary=benchmarks.compare(rows)
    assert summary['adaptive']['estimated_cost_usd']==1e-12
    report=currency.report({'summary':summary,'rows':rows,'exchange_rate':{'rate':80}},'INR')
    assert report['summary']['cost_improvement_pct']==summary['cost_improvement_pct']==50

def test_probability_percentage_and_finance_final_section_are_graded():
 from backend.app.benchmarks import grade
 p={'expected':{'type':'numeric','value':.028,'tolerance':1e-8}}
 assert grade(p,{'status':'completed','answer':'Inputs: 3 servers\n\n**Final answer:** 2.8%'})['correct']
 assert not grade(p,{'status':'completed','answer':'**Final answer:** 28%'})['correct']
 p={'expected':{'type':'numeric','value':2597.12,'tolerance':.01}}
 assert grade(p,{'status':'completed','answer':'### Given\nRate = 0.08\n\\[A=10000\\]\n### Final answer\n\n**Compound interest:** 2,597.12\n\n**Final amount:** 12,597.12'})['correct']
 assert not grade(p,{'status':'completed','answer':'### Final answer\nThe interest is 8.00'})['correct']
