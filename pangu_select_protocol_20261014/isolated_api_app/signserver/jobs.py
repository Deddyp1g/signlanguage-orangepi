from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Job:
    job_id: str
    frames: list[bytes]
    options: dict[str, Any]
    status: str = 'queued'
    stage: str = 'queued'
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    timeline: dict[str, float] = field(default_factory=dict)
    cancel_requested: bool = False
    protocol: dict[str, Any] = field(default_factory=dict)

    def mark(self, event: str) -> None:
        """Record the first moment a client can observe a pipeline milestone."""
        self.timeline.setdefault(
            event,
            round(max(0.0, (time.monotonic() - self.created_at) * 1000), 3),
        )


class JobManager:
    def __init__(self, pipeline, max_jobs=32, queue_size=1, timeout=15, ttl=180,
                 enhancement_timeout=4, audio_dir=None):
        self.pipeline, self.max_jobs, self.timeout, self.ttl = pipeline, max_jobs, timeout, ttl
        self.enhancement_timeout, self.audio_dir = enhancement_timeout, audio_dir
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=queue_size)
        self.jobs: dict[str, Job] = {}
        self._task: asyncio.Task | None = None
        self._enhancement_tasks: set[asyncio.Task] = set()
        self._enhancement_by_job: dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()

    async def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._consume(), name='signversion2-inference-worker')

    async def close(self):
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        tasks = list(self._enhancement_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._enhancement_tasks.clear()
        self._enhancement_by_job.clear()

    async def submit(self, frames, options, *, protocol=None):
        async with self._lock:
            self._purge()
            if len(self.jobs) >= self.max_jobs or self.queue.full():
                raise RuntimeError('识别队列已满，请稍后重试')
            options = dict(options or {})
            protocol = self._normalize_protocol(protocol or options)
            options.update(protocol)
            session_id = protocol.get('session_id')
            generation = protocol.get('generation')
            if session_id is not None and generation is not None:
                for existing in self.jobs.values():
                    if (existing.protocol.get('session_id') == session_id
                            and self._generation_value(existing.protocol.get('generation')) < generation
                            and existing.status not in {'succeeded', 'failed', 'cancelled'}):
                        self._supersede(existing)
            job = Job(str(uuid.uuid4()), frames, options, protocol=protocol)
            job.mark('queued_ms')
            self.jobs[job.job_id] = job
            try:
                self.queue.put_nowait(job)
            except asyncio.QueueFull:
                self.jobs.pop(job.job_id, None)
                raise RuntimeError('识别队列已满，请稍后重试')
            return job.job_id

    @staticmethod
    def _generation_value(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return -1

    @staticmethod
    def _normalize_protocol(protocol):
        value = {key: protocol.get(key) for key in (
            'session_id', 'generation', 'window_id', 'frame_start', 'frame_end', 'end_of_sentence'
        ) if key in protocol}
        for key in ('session_id', 'window_id'):
            if value.get(key) in ('', None):
                value.pop(key, None)
        if value.get('generation') in ('', None):
            value.pop('generation', None)
        else:
            try:
                value['generation'] = int(value['generation'])
            except (TypeError, ValueError) as exc:
                raise ValueError('generation 必须是整数') from exc
        for key in ('frame_start', 'frame_end'):
            if value.get(key) in ('', None):
                value.pop(key, None)
            else:
                try:
                    value[key] = int(value[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{key} 必须是整数') from exc
        if value.get('end_of_sentence') in ('', None):
            value.pop('end_of_sentence', None)
        else:
            value['end_of_sentence'] = JobManager._parse_bool(value['end_of_sentence'])
        return value

    @staticmethod
    def _parse_bool(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {'1', 'true', 'yes', 'on'}:
                return True
            if normalized in {'0', 'false', 'no', 'off'}:
                return False
        raise ValueError('end_of_sentence 必须是布尔值')

    def _supersede(self, job):
        job.cancel_requested = True
        task = self._enhancement_by_job.get(job.job_id)
        if task is not None:
            task.cancel()
        self._mark_cancelled(job)

    def get(self, job_id):
        self._purge()
        return self.jobs.get(job_id)

    async def cancel(self, job_id):
        """Cancel queued work or stop its pending enhancement publication."""
        async with self._lock:
            self._purge()
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job.status in {'succeeded', 'failed', 'cancelled'}:
                return self.serialize(job)
            job.cancel_requested = True
            task = self._enhancement_by_job.get(job_id)
            if task is not None:
                task.cancel()
                self._mark_cancelled(job)
            elif job.status == 'queued':
                self._mark_cancelled(job)
            else:
                job.status, job.stage = 'cancelling', 'cancelling'
                job.updated_at = time.monotonic()
            return self.serialize(job)

    def _purge(self):
        now = time.monotonic()
        for key, job in list(self.jobs.items()):
            if job.status in {'succeeded', 'failed', 'cancelled'} and now - job.updated_at > self.ttl:
                self.jobs.pop(key, None)

    async def _consume(self):
        while True:
            job = await self.queue.get()
            job.status, job.stage, job.updated_at = 'running', 'recognizing', time.monotonic()
            try:
                if job.cancel_requested:
                    self._mark_cancelled(job)
                    continue
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.pipeline.run, job.frames, job.options), self.timeout)
                if job.cancel_requested:
                    continue
                job.result = result
                job.mark('recognition_ready_ms')
                job.updated_at = time.monotonic()
                # Publish recognition immediately. Enhancement runs in its own
                # task so the single recognition consumer can accept the next
                # job without making the first subtitle wait for an LLM/TTS.
                job.stage = 'speech'
                enrich = getattr(self.pipeline, 'enrich', None)
                if enrich is not None and self.audio_dir is not None:
                    self._launch_enhancement(job, enrich)
                else:
                    job.status, job.stage = 'succeeded', 'complete'
                    job.mark('complete_ms')
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                if job.cancel_requested:
                    self._mark_cancelled(job)
                    continue
                job.status, job.stage = 'failed', 'complete'
                job.error = {'code': 'inference_timeout', 'message': '推理超时，请缩短手势或重试'}
                job.mark('complete_ms')
            except Exception as exc:
                if job.cancel_requested:
                    self._mark_cancelled(job)
                    continue
                job.status, job.stage = 'failed', 'complete'
                job.error = {'code': 'inference_failed', 'message': str(exc)}
                job.mark('complete_ms')
            finally:
                job.updated_at = time.monotonic()
                self.queue.task_done()

    def _launch_enhancement(self, job, enrich):
        task = asyncio.create_task(self._enhance(job, enrich), name=f'signversion2-enhancement-{job.job_id}')
        self._enhancement_tasks.add(task)
        self._enhancement_by_job[job.job_id] = task
        task.add_done_callback(lambda done: self._forget_enhancement(job.job_id, done))

    def _forget_enhancement(self, job_id, task):
        self._enhancement_tasks.discard(task)
        if self._enhancement_by_job.get(job_id) is task:
            self._enhancement_by_job.pop(job_id, None)

    async def _enhance(self, job, enrich):
        try:
            if job.cancel_requested:
                self._mark_cancelled(job)
                return

            async def publish_partial(value):
                if (self.jobs.get(job.job_id) is not job or job.cancel_requested
                        or not isinstance(value, dict)):
                    return
                job.result = value
                job.stage = 'speech'
                if value.get('rewrite_verified') is True:
                    job.mark('rewrite_ready_ms')
                if value.get('audio_url'):
                    job.mark('audio_ready_ms')
                job.updated_at = time.monotonic()

            parameters = inspect.signature(enrich).parameters
            kwargs = {'on_partial': publish_partial} if 'on_partial' in parameters else {}
            enhanced = await asyncio.wait_for(
                enrich(job.result, job.options, self.audio_dir, **kwargs), self.enhancement_timeout)
            if self.jobs.get(job.job_id) is not job or job.cancel_requested:
                return
            if job.cancel_requested:
                self._mark_cancelled(job)
                return
            if isinstance(enhanced, dict):
                job.result = enhanced
                if enhanced.get('rewrite_verified') is True:
                    job.mark('rewrite_ready_ms')
                if enhanced.get('audio_url'):
                    job.mark('audio_ready_ms')
            job.status, job.stage = 'succeeded', 'complete'
            job.mark('complete_ms')
        except asyncio.CancelledError:
            if job.cancel_requested:
                self._mark_cancelled(job)
                return
            raise
        except asyncio.TimeoutError:
            self._keep_original(job, 'enhancement_timeout', '语义/语音增强超时；仅保留原字幕')
        except Exception:
            self._keep_original(job, 'enhancement_error', '增强阶段失败；仅保留原字幕')
        finally:
            if self.jobs.get(job.job_id) is job:
                job.updated_at = time.monotonic()

    @staticmethod
    def _keep_original(job, status, error):
        if not isinstance(job.result, dict):
            job.status, job.stage = 'failed', 'complete'
            job.error = {'code': status, 'message': error}
            job.mark('complete_ms')
            return
        rewritten = job.result.get('rewrite_verified') is True
        original = job.result.get('recognized_text', job.result.get('generated_sentence', ''))
        job.result = {
            key: value for key, value in job.result.items()
            if not key.startswith('_') and key not in {'candidates', 'candidate_config'}
        }
        if rewritten:
            job.result.update({
                'audio_url': None,
                'audio_filename': None,
                'audio_error': error,
            })
        else:
            job.result.update({
                'generated_sentence': original,
                'rewrite_action': 'hold',
                'rewrite_status': status,
                'rewrite_verified': False,
                'rewrite_error': error,
                'audio_url': None,
                'audio_filename': None,
                'audio_error': error,
            })
        job.status, job.stage = 'succeeded', 'complete'
        job.mark('complete_ms')

    @staticmethod
    def _mark_cancelled(job):
        job.status, job.stage = 'cancelled', 'cancelled'
        job.updated_at = time.monotonic()
        job.mark('cancelled_ms')
        job.mark('complete_ms')

    @staticmethod
    def serialize(job):
        if not job:
            return None
        data = {'job_id': job.job_id, 'status': job.status, 'stage': job.stage}
        data.update(job.protocol)
        data['protocol'] = dict(job.protocol)
        data['timeline'] = dict(job.timeline)
        if job.result is not None:
            data['result'] = JobManager._public_result(job.result)
        if job.error is not None:
            data['error'] = job.error
        return data

    @staticmethod
    def _public_result(value):
        if isinstance(value, dict):
            return {
                key: JobManager._public_result(item)
                for key, item in value.items()
                if not key.startswith('_') and key not in {'log_probs', 'vocabulary'}
            }
        if isinstance(value, list):
            return [JobManager._public_result(item) for item in value]
        return value
