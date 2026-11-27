import io
import asyncio
import time
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image


def jpeg():
    stream = io.BytesIO()
    Image.new('RGB', (320, 180), 'white').save(stream, 'JPEG')
    return stream.getvalue()


def test_configuration_uses_absolute_paths_and_local_binding(tmp_path):
    from signserver.config import Settings
    settings = Settings.from_env({'SIGNVERSION2_DATA_DIR': str(tmp_path)})
    assert settings.host == '127.0.0.1'
    assert settings.data_dir == tmp_path
    assert settings.asset_dir.is_absolute()


def test_configuration_bounds_emotion_sampling_for_low_latency(tmp_path):
    from signserver.config import Settings
    settings = Settings.from_env({'SIGNVERSION2_DATA_DIR': str(tmp_path), 'SIGNVERSION2_EMOTION_FRAME_COUNT': '7'})
    assert settings.emotion_frame_count == 7
    with pytest.raises(ValueError, match='EMOTION_FRAME_COUNT'):
        Settings.from_env({'SIGNVERSION2_EMOTION_FRAME_COUNT': '53'})


def test_remote_binding_requires_token():
    from signserver.config import Settings
    with pytest.raises(ValueError, match='TOKEN'):
        Settings.from_env({'SIGNVERSION2_HOST': '0.0.0.0'})


def test_upload_store_is_single_use_and_expires():
    from signserver.storage import FrameStore, StoreError
    now = [1.0]
    store = FrameStore(max_bytes=100, max_sessions=2, ttl=10, clock=lambda: now[0])
    sid = store.put([b'123'])
    assert store.take(sid) == [b'123']
    with pytest.raises(StoreError):
        store.take(sid)
    sid = store.put([b'123'])
    now[0] = 12
    with pytest.raises(StoreError):
        store.take(sid)
    assert store.stats()['bytes'] == 0


def test_capacity_limits_release_expired_sessions():
    from signserver.storage import FrameStore, StoreError
    now = [0]
    store = FrameStore(max_bytes=5, max_sessions=1, ttl=10, clock=lambda: now[0])
    store.put([b'1234'])
    with pytest.raises(StoreError) as exc:
        store.put([b'12'])
    assert exc.value.status_code == 429
    now[0] = 11
    assert store.put([b'12'])


def test_frame_validation_rejects_corrupt_and_huge_inputs():
    from signserver.storage import normalize_frames, StoreError
    with pytest.raises(StoreError):
        normalize_frames([b'not an image'])
    with pytest.raises(StoreError):
        normalize_frames([jpeg()], max_frame_bytes=4)
    frames = normalize_frames([jpeg()])
    assert Image.open(io.BytesIO(frames[0])).size == (256, 256)


def test_cleanup_only_removes_expired_generated_audio(tmp_path):
    import os
    from signserver.storage import cleanup_audio
    for name in ('audio_12345678-1234-1234-1234-123456789012.mp3', 'kiosk_app.log', 'keep.mp3'):
        (tmp_path / name).write_bytes(b'keep')
        os.utime(tmp_path / name, (1, 1))
    assert cleanup_audio(tmp_path, ttl=10, now=100) == 1
    assert (tmp_path / 'kiosk_app.log').exists()
    assert (tmp_path / 'keep.mp3').exists()


@pytest.mark.asyncio
async def test_job_publishes_recognition_before_enrichment(tmp_path):
    from signserver.jobs import JobManager

    enrichment_started = asyncio.Event()
    release_enrichment = asyncio.Event()

    class Pipeline:
        def run(self, frames, options):
            return {'recognized_text': '我 去 学校', 'generated_sentence': '我 去 学校', 'tokens': []}

        async def enrich(self, result, options, audio_dir):
            enrichment_started.set()
            await release_enrichment.wait()
            return {**result, 'generated_sentence': '我去学校。', 'audio_url': '/download/audio.mp3'}

    manager = JobManager(Pipeline(), queue_size=1, timeout=2, enhancement_timeout=2, audio_dir=tmp_path)
    await manager.start()
    try:
        job_id = await manager.submit([b'frame'], {})
        await asyncio.wait_for(enrichment_started.wait(), 1)
        partial = manager.get(job_id)
        assert partial.stage == 'speech'
        assert partial.status == 'running'
        assert partial.result['generated_sentence'] == '我 去 学校'
        release_enrichment.set()
        for _ in range(20):
            if manager.get(job_id).status == 'succeeded':
                break
            await asyncio.sleep(0.01)
        complete = manager.get(job_id)
        assert complete.stage == 'complete'
        assert complete.result['generated_sentence'] == '我去学校。'
    finally:
        await manager.close()
