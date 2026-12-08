"""Camera/image removal must not expose an alternate image execution path."""
import uuid
import pytest
from fastapi.testclient import TestClient
from backend.app import storage,intent,routing
from backend.app.main import app
from backend.app.execution import Execution
from backend.app.schemas import Request,Budget


def test_image_upload_and_detector_endpoint_are_removed():
    c=TestClient(app)
    response=c.post('/api/uploads',files={'file':('photo.png',b'not-needed-image-feature-removed','image/png')})
    assert response.status_code==400 and 'removed' in response.text
    assert c.post('/api/vision/detect',json={'attachment_id':'old-image'}).status_code==404
    assert not {'object_detector','image_ocr'} & set(routing.TOOLS)


def test_saved_image_is_preserved_but_cannot_be_run():
    aid=uuid.uuid4().hex
    with storage.db() as db:db.execute("INSERT INTO attachments(id,name,mime,payload,created,owner_id) VALUES(?,?,?,?,datetime('now'),?)",(aid,'old.png','image/png',b'historical-bytes','__local__'))
    c=TestClient(app);response=c.post('/api/runs',json={'prompt':'Describe image','attachment_ids':[aid]})
    assert response.status_code==400 and 'removed' in response.text
    with storage.db() as db:assert bytes(db.execute('SELECT payload FROM attachments WHERE id=?',(aid,)).fetchone()[0])==b'historical-bytes'
    with pytest.raises(routing.NoFeasibleRoute):routing.plan(Request(prompt='Describe image',baseline=True),{'group':'vision'})

@pytest.mark.asyncio
async def test_standard_text_still_runs():
    ex=Execution(Request(prompt='Calculate 12*13',provider_mode='LOCAL_ONLY',budget=Budget(model_calls=0)))
    await ex.run();assert ex.trace['status']=='completed' and '156' in ex.trace['answer']
