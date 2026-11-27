from __future__ import annotations

import asyncio
import io
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import Settings
from .jobs import JobManager
from .pipeline import TranslationPipeline
from .storage import AUDIO_NAME, FrameStore, StoreError, cleanup_audio, normalize_frames
from api_readiness import (
    PANGU_READY_TIMEOUT_SECONDS,
    probe_api_dependencies_ready,
    probe_pangu_ready,
    probe_tts_ready,
    wait_for_api_dependencies_ready,
)


def create_app(
    settings=None,
    service=None,
    pangu_probe=None,
    pangu_timeout_seconds=None,
    tts_probe=None,
):
    settings = settings or Settings.from_env()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    frame_store = FrameStore(settings.cache_bytes, settings.cache_sessions, settings.cache_ttl)
    pipeline = service or TranslationPipeline(settings)
    jobs = JobManager(pipeline, settings.max_jobs, settings.queue_size, settings.inference_timeout,
                      settings.job_ttl, settings.enhancement_timeout, settings.audio_dir)
    pangu_probe = pangu_probe or probe_pangu_ready
    tts_probe = tts_probe or probe_tts_ready
    pangu_timeout_seconds = float(
        pangu_timeout_seconds
        if pangu_timeout_seconds is not None
        else PANGU_READY_TIMEOUT_SECONDS
    )

    @asynccontextmanager
    async def lifespan(app):
        app.state.settings, app.state.service, app.state.jobs, app.state.frame_store = settings, pipeline, jobs, frame_store
        await wait_for_api_dependencies_ready(
            pangu_probe,
            tts_probe,
            timeout_seconds=pangu_timeout_seconds,
        )
        if hasattr(pipeline, 'start'):
            started = pipeline.start()
            if asyncio.iscoroutine(started): await started
        if hasattr(pipeline, 'warmup'):
            await asyncio.wait_for(asyncio.to_thread(pipeline.warmup), settings.startup_timeout)
        await jobs.start()
        yield
        await jobs.close()
        if hasattr(pipeline, 'close'):
            closed = pipeline.close()
            if asyncio.iscoroutine(closed): await closed

    app = FastAPI(title='signversion2', version='3.0.0', lifespan=lifespan, docs_url='/api/docs')
    app.mount('/static', StaticFiles(directory=str(settings.source_dir / 'static')), name='static')
    templates = Jinja2Templates(directory=str(settings.source_dir / 'templates'))

    @app.middleware('http')
    async def request_guard(request: Request, call_next):
        if request.headers.get('content-length') and int(request.headers['content-length']) > settings.max_upload_bytes:
            return JSONResponse({'status': 'error', 'code': 'upload_too_large', 'message': '上传内容超过大小限制'}, status_code=413)
        host = request.headers.get('host', '').split(':', 1)[0]
        origin = request.headers.get('origin')
        if host not in settings.allowed_hosts:
            raise HTTPException(400, '不允许的 Host')
        if origin and not origin.startswith(('http://127.0.0.1', 'http://localhost', 'http://[::1]')):
            return JSONResponse({'status':'error','message':'不允许的来源'}, status_code=403)
        if settings.api_token and request.url.path not in {'/health/live'}:
            auth = request.headers.get('authorization', '')
            if auth != f'Bearer {settings.api_token}':
                return JSONResponse({'status':'error','message':'需要访问令牌'}, status_code=401)
        if request.method == 'POST' and request.url.path in {
            '/save_frames_batch', '/save_frame', '/api/v1/jobs', '/process_files',
        }:
            dependency = await pangu_probe()
            if dependency.get('ready') is not True:
                return JSONResponse(
                    {
                        'status': 'error',
                        'code': 'pangu_not_ready',
                        'message': '盘古 NPU 尚未 ready，请稍后重试',
                        'dependency': dependency,
                    },
                    status_code=503,
                )
        return await call_next(request)

    def error(exc):
        if isinstance(exc, StoreError): return JSONResponse({'status':'error','code':exc.code,'message':str(exc)}, status_code=exc.status_code)
        return JSONResponse({'status':'error','message':str(exc)}, status_code=400)

    @app.get('/', response_class=HTMLResponse)
    async def index(request: Request): return templates.TemplateResponse(request=request, name='camera.html')

    @app.get('/camera', response_class=HTMLResponse)
    async def camera(request: Request): return templates.TemplateResponse(request=request, name='camera.html')

    @app.get('/health/live')
    async def live(): return {'status':'ok'}

    @app.get('/health/ready')
    async def ready():
        value = pipeline.health() if hasattr(pipeline, 'health') else pipeline.status()
        dependency = await probe_api_dependencies_ready(pangu_probe, tts_probe)
        value = dict(value)
        value['dependencies'] = dependency['dependencies']
        value['ready'] = bool(value.get('ready') and dependency['ready'])
        return JSONResponse(value, status_code=200 if value.get('ready') else 503)

    @app.get('/api/npu_status')
    async def npu_status():
        value = pipeline.health() if hasattr(pipeline, 'health') else pipeline.status()
        value.update({'status':'success','use_npu':settings.use_npu,'target_frame_count':settings.max_frames,
                      'max_record_seconds':settings.max_record_seconds,
                      'emotion_frame_count':settings.emotion_frame_count})
        return value

    @app.post('/save_frames_batch')
    async def save_frames_batch(request: Request, frames: list[UploadFile] = File(...)):
        try:
            raw = []
            total = 0
            for upload in frames:
                data = await upload.read(settings.max_frame_bytes + 1)
                total += len(data)
                if total > settings.max_upload_bytes: raise StoreError('上传内容超过大小限制', 413, 'upload_too_large')
                raw.append(data)
            normalized = normalize_frames(raw, settings.max_frames, settings.max_frame_bytes)
            sid = frame_store.put(normalized)
            return {'status':'success','session_id':sid,'frame_count':len(normalized)}
        except Exception as exc: return error(exc)

    @app.post('/save_frame')
    async def save_frame(frame: UploadFile = File(...)):
        if not frame.filename or '/' in frame.filename or '\\' in frame.filename or '..' in frame.filename:
            return error(StoreError('无效的文件名'))
        try:
            data = await frame.read(settings.max_frame_bytes + 1)
            normalized = normalize_frames([data], 1, settings.max_frame_bytes)
            sid = frame_store.put(normalized)
            return {'status':'success','session_id':sid,'frame_count':1}
        except Exception as exc: return error(exc)

    async def take_session(session_id):
        if not session_id: raise StoreError('缺少 session_id', 422, 'session_required')
        return frame_store.take(session_id)

    @app.post('/api/v1/jobs', status_code=202)
    async def submit_job(session_id: str = Form(...), generation: int | None = Form(None),
                         window_id: str = Form(''), frame_start: int | None = Form(None),
                         frame_end: int | None = Form(None), end_of_sentence: bool | None = Form(None),
                         gender: str = Form('中性'), voice_library: str = Form(''), voice: str = Form('')):
        try:
            frames = await take_session(session_id)
            protocol = {
                'session_id': session_id,
                'generation': generation,
                'window_id': window_id,
                'frame_start': frame_start,
                'frame_end': frame_end,
                'end_of_sentence': end_of_sentence,
            }
            protocol = {key: value for key, value in protocol.items() if value not in ('', None)}
            job_id = await jobs.submit(
                frames,
                {'gender':gender,'voice_library':voice_library,'voice':voice},
                protocol=protocol,
            )
            return {'status':'accepted','job_id':job_id, **protocol, 'protocol': protocol}
        except RuntimeError as exc: return JSONResponse({'status':'error','message':str(exc)}, status_code=429)
        except Exception as exc: return error(exc)

    @app.get('/api/v1/jobs/{job_id}')
    async def get_job(job_id: str):
        job = jobs.get(job_id)
        if not job: raise HTTPException(404, '任务不存在或已过期')
        return jobs.serialize(job)

    @app.post('/api/v1/jobs/{job_id}/cancel', status_code=202)
    async def cancel_job(job_id: str):
        job = await jobs.cancel(job_id)
        if not job:
            raise HTTPException(404, '任务不存在或已过期')
        return job

    @app.post('/process_files')
    async def legacy_process(session_id: str = Form(...), gender: str = Form('中性'), voice_library: str = Form(''), voice: str = Form('')):
        try:
            frames = await take_session(session_id)
            options = {'gender':gender,'voice_library':voice_library,'voice':voice}
            result = await asyncio.wait_for(asyncio.to_thread(pipeline.run, frames, options), settings.inference_timeout)
            enrich = getattr(pipeline, 'enrich', None)
            if enrich is not None:
                result = await asyncio.wait_for(enrich(result, options, settings.audio_dir), settings.enhancement_timeout)
            return result
        except Exception as exc: return error(exc)

    @app.get('/api/voices')
    async def voices(gender: str = '', voice_library: str = ''):
        return {'status':'success','voices': pipeline.voices(gender, voice_library) if hasattr(pipeline, 'voices') else []}

    @app.get('/download/{filename}')
    async def download(filename: str, range: str | None = Header(default=None)):
        if not AUDIO_NAME.fullmatch(filename): raise HTTPException(400, '无效的文件请求')
        path = settings.audio_dir / filename
        if not path.is_file(): raise HTTPException(404, '文件不存在')
        size = path.stat().st_size
        media_type = 'audio/wav' if path.suffix == '.wav' else 'audio/mpeg'
        if not range: return FileResponse(path, media_type=media_type)
        match = re.fullmatch(r'bytes=(\d+)-(\d*)', range)
        if not match: raise HTTPException(416, '无效的 Range')
        start, end = int(match.group(1)), int(match.group(2) or size - 1)
        if start >= size or end < start: raise HTTPException(416, 'Range 超出文件范围')
        end=min(end,size-1)
        def body():
            with path.open('rb') as stream:
                stream.seek(start); yield stream.read(end-start+1)
        return StreamingResponse(body(), status_code=206, media_type=media_type, headers={'Content-Range':f'bytes {start}-{end}/{size}','Accept-Ranges':'bytes','Content-Length':str(end-start+1)})

    @app.post('/cleanup_temp')
    async def cleanup(request: Request, folder: str = Form('temp')):
        if request.headers.get('content-type', '').split(';', 1)[0] == 'application/json':
            payload = await request.json()
            folder = payload.get('folder', '')
        if folder != 'temp': return error(StoreError('不允许清空该文件夹',403,'forbidden'))
        count=cleanup_audio(settings.audio_dir, settings.audio_ttl)
        return {'status':'success','message':f'清理 {count} 个音频文件'}

    return app
