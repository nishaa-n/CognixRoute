from copy import deepcopy
from backend.app import benchmarks as b


def test_active_selection_excludes_image_but_retains_audio_and_documents():
    cases=[{'id':'image','category':'image'}, {'id':'audio','category':'audio_transcription'}, {'id':'pdf','category':'document_qa'}, {'id':'hidden-image','category':'custom','attachments':['chart.PNG']}]
    assert [c['id'] for c in b.select(cases)]==['audio','pdf']
    assert [c['id'] for c in b.select(cases,count=1)]==['audio']
    assert len(b.exclusions(cases))==2 and len(cases)==4


def test_historical_projection_preserves_rows_and_excludes_image_denominators():
    def row(category,arm):
        return dict(case_id=category,category=category,arm=arm,status='completed',correct=category!='vision',duration_ms=10,cost=0,tokens=1,model_calls=0,tool_calls=1,escalations=0)
    rows=[row(c,a) for c in ('vision','audio_transcription') for a in ('adaptive','fixed')]
    state={'rows':rows,'summary':{'original':True}};before=deepcopy(state)
    projected=b.display_state(state)
    assert projected['summary']['adaptive']['attempted']==1
    assert projected['summary']['fixed']['task_success_rate']==1
    assert projected['summary']['excluded_image_executions']==2
    assert projected['summary']['excluded_image_cases']==1
    assert projected['rows']==before['rows'] and state==before


def test_saved_benchmark_api_recalculates_without_rewriting_storage():
    import json
    from fastapi.testclient import TestClient
    from backend.app import storage, custom_datasets
    from backend.app.main import app
    row=dict(case_id='retired',category='vision',arm='adaptive',status='failed',correct=False,duration_ms=12,cost=0,tokens=0,model_calls=0,tool_calls=0,escalations=0)
    state={'id':'retired-test','mode':'live','owner':custom_datasets.owner(),'rows':[row],'summary':{'original':True}}
    raw=json.dumps(state)
    with storage.db() as conn:conn.execute('INSERT INTO benchmarks(id,mode,payload) VALUES(?,?,?)',('retired-test','live',raw))
    client=TestClient(app)
    response=client.get('/api/benchmarks/retired-test')
    assert response.status_code==200
    assert response.json()['summary']['adaptive']['attempted']==0
    assert response.json()['summary']['excluded_image_executions']==1
    assert response.json()['rows']==[row]
    assert client.get('/api/benchmarks?mode=live').json()[0]['summary']['excluded_image_cases']==1
    with storage.db() as conn:assert conn.execute('SELECT payload FROM benchmarks WHERE id=?',('retired-test',)).fetchone()[0]==raw
