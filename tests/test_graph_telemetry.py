import pytest
from backend.app.execution import Execution
from backend.app.schemas import Request

@pytest.mark.asyncio
async def test_actual_local_execution_records_measured_stage_durations():
    execution=Execution(Request(prompt='Calculate 12*13',mode='live'))
    await execution.run()
    trace=execution.trace
    assert trace['status']=='completed'
    assert trace['model_calls']==0
    for kind in ('analysis','plan'):
        event=next(e for e in trace['events'] if e['event']==kind)
        assert 0<=event['duration_ms']<=event['elapsed_ms']+1
    assert any(e['event']=='node_finished' and e['node']['duration_ms']>=0 for e in trace['events'])
