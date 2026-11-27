import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image


class Service:
    """Boundary substitute: HTTP validation/storage run for real, no NPU in API tests."""
    async def start(self): pass
    async def close(self): pass
    def health(self):
        return {'ready': True, 'worker': {'state': 'ready'}, 'models': {}, 'face_detector': True,
                'emotion_classifier': True, 'sign_backbone': True}
    def run(self, frames, options):
        return {'status': 'success', 'generated_sentence': '你好', 'combined_emotion': '未知',
                'audio_url': None, 'audio_error': '未配置语音', 'keywords': ['你好'], 'total_time': .1}
    def voices(self, gender, library): return []


@pytest.fixture
def app(tmp_path):
    from signserver.api import create_app
    from signserver.config import Settings
    settings = Settings.from_env({'SIGNVERSION2_DATA_DIR': str(tmp_path), 'SIGNVERSION2_API_TOKEN': 'test-token'})
    return create_app(settings, Service())


@pytest.fixture
def client(app):
    with TestClient(app, headers={'Authorization': 'Bearer test-token'}) as c:
        yield c


def test_no_request_can_write_user_supplied_filename(client, tmp_path):
    raw = io.BytesIO(); Image.new('RGB', (8,8)).save(raw, 'JPEG')
    response = client.post('/save_frame', files={'frame': ('../../escape.jpg', raw.getvalue(), 'image/jpeg')})
    assert response.status_code == 400
    assert not (tmp_path / 'escape.jpg').exists()


def test_batch_and_async_job_keep_existing_response_fields(client):
    raw=io.BytesIO(); Image.new('RGB', (8,8)).save(raw,'JPEG')
    uploaded=client.post('/save_frames_batch', files={'frames': ('0.jpg',raw.getvalue(),'image/jpeg')})
    assert uploaded.status_code == 200
    sid=uploaded.json()['session_id']
    submitted=client.post('/api/v1/jobs', data={'session_id':sid})
    assert submitted.status_code == 202
    job_id = submitted.json()['job_id']
    result = None
    for _ in range(20):
        result=client.get('/api/v1/jobs/'+job_id).json()
        if result['status'] in {'succeeded', 'failed'}:
            break
    assert result['status'] == 'succeeded'
    assert result['result']['generated_sentence']=='你好'
    assert client.post('/api/v1/jobs', data={'session_id':sid}).status_code==404


def test_missing_session_never_reuses_another_recording(client):
    assert client.post('/process_files', data={'session_id':'missing'}).status_code == 404
    assert client.post('/process_files').status_code == 422


def test_invalid_origin_is_rejected_even_with_token(client):
    response=client.post('/cleanup_temp', json={'folder':'temp'},headers={'Origin':'https://evil.example'})
    assert response.status_code==403


def test_unauthenticated_remote_request_is_rejected(app):
    with TestClient(app) as c:
        assert c.get('/api/npu_status').status_code==401


def test_audio_range_is_exact_and_invalid_range_is_416(client,app):
    path=app.state.settings.audio_dir/'audio_12345678-1234-1234-1234-123456789012.mp3'
    path.write_bytes(bytes(range(100)))
    response=client.get('/download/'+path.name,headers={'Range':'bytes=10-19'})
    assert response.status_code==206
    assert response.content==bytes(range(10,20))
    assert response.headers['content-range']=='bytes 10-19/100'
    assert client.get('/download/'+path.name,headers={'Range':'bytes=200-300'}).status_code==416


def test_body_limit_applies_without_trusting_content_length(client,app):
    response=client.post('/save_frames_batch',content=b'x'*(app.state.settings.max_upload_bytes+1))
    assert response.status_code==413


def test_cleanup_cannot_delete_log_or_live_audio(client,app):
    log=app.state.settings.audio_dir/'keep.log';log.write_text('keep')
    response=client.post('/cleanup_temp',json={'folder':'temp'})
    assert response.status_code==200 and log.exists()
    assert client.post('/cleanup_temp',json={'folder':'../../'}).status_code==403
