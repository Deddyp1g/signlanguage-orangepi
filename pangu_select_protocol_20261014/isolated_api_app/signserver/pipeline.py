from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

from device_policy import DevicePolicyError, assess_tfnet_deployment, require_tfnet_deployment
from signcore.ctc import ctc_prefix_beam_search

from .providers import ProviderService
from .rewrite_fallback import safety_hold_reason, uncertainty_indices
from .speculative_tts import preview_rewrite
from .timing import ensure_timing, mark_timing
from .voices import get_available_voices


class PipelineError(RuntimeError):
    pass


class TranslationPipeline:
    """Lazy model boundary. The HTTP process never imports model weights."""

    def __init__(self, settings):
        self.settings = settings
        self._emotion = None
        self._sign = None
        self._tts = None
        self._started = False
        self.providers = ProviderService()
        self._readiness = assess_tfnet_deployment()
        self._status: dict[str, Any] = {
            'ready': False,
            'readiness': dict(self._readiness),
            'models': {},
            'worker': {'state': 'cold'},
        }

    def start(self):
        if self._started:
            return self._status
        os.environ.setdefault('SIGNVERSION2_ASSET_DIR', str(self.settings.asset_dir))
        os.environ.setdefault('SIGNVERSION2_TORCH_THREADS', str(self.settings.torch_threads))
        self._started = True
        self._status = {
            'ready': False,
            'readiness': dict(self._readiness),
            'models': {},
            'worker': {'state': 'ready'},
        }
        return self._status

    def warmup(self):
        self.start()
        try:
            require_tfnet_deployment()
        except DevicePolicyError as exc:
            self._mark_not_ready(exc.report, state="degraded", error=str(exc))
            return self.health()

        from io import BytesIO
        from PIL import Image

        stream = BytesIO()
        Image.new('RGB', (256, 256), 'black').save(stream, 'JPEG', quality=85)
        try:
            self.run([stream.getvalue()], {})
        except PipelineError as exc:
            if not isinstance(exc.__cause__, DevicePolicyError):
                raise
            self._mark_not_ready(exc.__cause__.report, state="degraded", error=str(exc.__cause__))
        return self.health()

    def _mark_not_ready(self, readiness, *, state, error):
        self._status.update({
            'ready': False,
            'readiness': dict(readiness),
            'worker': {'state': state},
            'last_error': error,
        })

    def status(self):
        value = dict(self._status)
        value['readiness'] = dict(self._status.get('readiness', {}))
        value['models'] = dict(self._status.get('models', {}))
        return value

    def health(self):
        value = self.status()
        value['provider'] = {
            'rewrite': self.providers.rewrite_provider,
            'tts': self.providers.tts_provider,
            'local_llm_adapter': self.providers.local_lora_adapter or None,
        }
        return value

    def voices(self, gender, library):
        return get_available_voices(gender, library)

    def run(self, frames: list[bytes], options: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        timings = ensure_timing()
        self.start()
        try:
            readiness = require_tfnet_deployment()
            self._status['readiness'] = dict(readiness)
            from emotion_recognizer import EmotionRecognizer
            from TFNET.infer import get_engine
            from PIL import Image
            import cv2
            import io
            import numpy as np

            model_init_started = time.perf_counter()
            if self._emotion is None:
                root = self.settings.asset_dir
                self._emotion = EmotionRecognizer(
                    ckpt_path=str(root / 'model' / 'resnet18_best.pth'),
                    yolo_weights_path=str(root / 'model' / 'yolov8n-face.pt'),
                    emotion_om_path=str(root / 'npu_models' / 'emotion_resnet18.om'),
                    yolo_om_path=str(root / 'npu_models' / 'yolov8n_face.om'),
                )
            if self._sign is None:
                self._sign = get_engine()
            mark_timing(timings, 'model_init_ms', model_init_started)

            decode_started = time.perf_counter()
            images = []
            for raw in frames:
                encoded = np.frombuffer(raw, dtype=np.uint8)
                image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if image_bgr is None:
                    raise ValueError('无法解码图片')
                images.append(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            mark_timing(timings, 'decode_ms', decode_started)

            tfnet_started = time.perf_counter()
            detailed_arrays = getattr(self._sign, 'predict_image_arrays_detailed', None)
            detailed = getattr(self._sign, 'predict_image_bytes_detailed', None)
            if detailed_arrays:
                sign = detailed_arrays(images)
                text = sign.get('text', '')
            elif detailed:
                sign = detailed(frames)
                text = sign.get('text', '')
            else:
                text = self._sign.predict_image_bytes(frames)
                sign = {'text': text, 'tokens': [], 'confidence_method': 'unavailable'}
            mark_timing(timings, 'tfnet_ms', tfnet_started)

            emotion_prepare_started = time.perf_counter()
            emotion_images = self._sample_images(images, self.settings.emotion_frame_count)
            mark_timing(timings, 'emotion_prepare_ms', emotion_prepare_started)

            emotion_started = time.perf_counter()
            emotion = self._emotion.recognize_from_images(emotion_images)
            mark_timing(timings, 'emotion_ms', emotion_started)

            postprocess_started = time.perf_counter()
            keywords = [x for x in text.split() if x]
            if not keywords and text:
                keywords = [text]
            # Deterministic local first result: cloud/local semantic enrichment is a later stage.
            sentence = ' '.join(keywords) if keywords else text
            result = {
                'status': 'success', 'recognized_text': text, 'generated_sentence': sentence,
                'combined_emotion': emotion, 'keywords': keywords, 'raw_results': [text] if text else [],
                'tokens': sign.get('tokens', []), 'confidence_method': sign.get('confidence_method'),
                'uncalibrated': bool(sign.get('uncalibrated', True)),
                'audio_url': None, 'audio_filename': None, 'audio_error': '语音服务尚未完成',
                'timings': timings,
            }
            for private_key in ('_ctc_evidence', '_ctc_evidence_status'):
                if private_key in sign:
                    result[private_key] = sign[private_key]
            if isinstance(sign.get('_npu_stage_timing'), dict):
                result['npu_stage_timing'] = dict(sign['_npu_stage_timing'])
                for stage, value in sign['_npu_stage_timing'].items():
                    if stage == 'total':
                        continue
                    timings[f'tfnet_{stage}_ms'] = value
            mark_timing(timings, 'postprocess_ms', postprocess_started)
            timings['frame_count'] = len(frames)
            timings['inference_ms'] = round((time.perf_counter() - start) * 1000.0, 3)
            # Preserve the original seconds field for existing consumers.
            timings['inference'] = round(timings['inference_ms'] / 1000.0, 4)
            self._status.update({'ready': True, 'models': {'emotion': True, 'face': True, 'sign': True}})
            return result
        except DevicePolicyError as exc:
            self._mark_not_ready(exc.report, state="degraded", error=str(exc))
            raise PipelineError(str(exc)) from exc
        except Exception as exc:
            self._status.update({'ready': False, 'last_error': str(exc)})
            raise PipelineError(f'推理失败: {exc}') from exc

    async def enrich(
        self,
        result: dict[str, Any],
        options: dict[str, Any],
        audio_dir: Path,
        *,
        on_partial=None,
    ):
        output = {key: value for key, value in dict(result).items() if not key.startswith('_')}
        timings = ensure_timing(output.get('timings'))
        output['timings'] = timings
        enrich_started = time.perf_counter()
        output['uncertain_gloss_indices'] = uncertainty_indices(output)
        hold_reason = safety_hold_reason(output)
        if hold_reason is not None:
            mark_timing(timings, 'enrich_ms', enrich_started)
            return self._hold_without_provider(output, *hold_reason)
        evidence = result.get('_ctc_evidence')
        if not isinstance(evidence, dict):
            return self._hold_without_provider(output, 'hold_no_evidence', '没有可用的 CTC 证据')
        candidate_started = time.perf_counter()
        try:
            beam = ctc_prefix_beam_search(
                evidence.get('log_probs'),
                input_length=evidence.get('input_length'),
                blank_id=evidence.get('blank_id', 0),
                beam_width=self._candidate_setting('candidate_beam_width', 10),
                top_n=self._candidate_setting('candidate_top_n', 3),
                vocabulary=evidence.get('vocabulary'),
                token_prune_top_k=self._candidate_setting('candidate_token_prune_top_k', 32),
            )
        except Exception as exc:
            output['candidate_status'] = 'candidate_error'
            output['candidate_config'] = {}
            output['candidates'] = []
            mark_timing(timings, 'candidate_ms', candidate_started)
            mark_timing(timings, 'enrich_ms', enrich_started)
            return self._hold_without_provider(output, 'candidate_error', self._safe_error(exc))
        mark_timing(timings, 'candidate_ms', candidate_started)

        output['candidate_status'] = beam.status
        output['candidate_config'] = dict(beam.config)
        output['candidates'] = [
            {key: row[key] for key in ('id', 'gloss', 'score', 'score_kind', 'token_ids')}
            for row in beam.candidates
        ]
        hold_reason = safety_hold_reason(output)
        if hold_reason is not None:
            mark_timing(timings, 'enrich_ms', enrich_started)
            return self._hold_without_provider(output, *hold_reason)
        if beam.status != 'ok' or not output['candidates']:
            mark_timing(timings, 'enrich_ms', enrich_started)
            return self._hold_without_provider(output, 'hold_no_evidence', '没有有效候选，保留原字幕')
        preview_enabled = os.environ.get('SIGNVERSION2_SPECULATIVE_TTS', '1').lower() in {
            '1', 'true', 'yes', 'on',
        }
        preview = preview_rewrite(output) if preview_enabled else None
        preview_task = None
        preview_started_ms = None
        if preview is not None:
            preview_output = dict(output)
            preview_output.update({
                'generated_sentence': preview['text'],
                'rewrite_action': 'rewrite',
                'rewrite_status': 'speculative_preview',
                'rewrite_verified': True,
                'rewrite_candidate_id': preview['candidate_id'],
                'rewrite_metadata': {
                    'provider': 'deterministic-preview',
                    'semantic_proof': True,
                    'deterministic_reorder_rules': list(preview['rules']),
                },
            })
            # The preview is never published directly.  Its bytes are usable
            # only after OpenPangu returns the exact same verified sentence.
            preview_task = asyncio.create_task(
                self.providers.synthesize(preview_output, options, audio_dir),
                name='signversion2-speculative-tts',
            )
            preview_started_ms = (time.perf_counter() - enrich_started) * 1000
        try:
            rewrite_started = time.perf_counter()
            rewritten = await self.providers.rewrite(output, options)
            rewrite_done_ms = (time.perf_counter() - rewrite_started) * 1000
            rewritten_timings = ensure_timing(rewritten.get('timings'))
            rewritten['timings'] = rewritten_timings
            rewritten_timings['rewrite_ms'] = round(rewrite_done_ms, 3)
            if on_partial is not None:
                await on_partial(rewritten)
            if preview_task is not None:
                same_verified_text = (
                    rewritten.get('rewrite_verified') is True
                    and rewritten.get('generated_sentence') == preview['text']
                )
                if same_verified_text:
                    try:
                        preview_result = await preview_task
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        preview_result = None
                    if isinstance(preview_result, dict) and preview_result.get('audio_url'):
                        for key in ('audio_url', 'audio_filename', 'audio_error', 'audio_metadata'):
                            if key in preview_result:
                                rewritten[key] = preview_result[key]
                        metadata = rewritten.setdefault('rewrite_metadata', {})
                        metadata['speculative_tts'] = 'verified_preview'
                        timings = rewritten.setdefault('timings', {})
                        timings.update({
                            'speculative_tts': 'verified_preview',
                            'speculative_tts_started_ms': round(preview_started_ms or 0.0, 3),
                            'rewrite_done_ms': round(rewrite_done_ms, 3),
                            'speculative_tts_ready_after_rewrite_ms': round(
                                (time.perf_counter() - enrich_started) * 1000, 3,
                            ),
                        })
                        rewritten_timings['tts_ms'] = round(
                            (time.perf_counter() - rewrite_started) * 1000 - rewrite_done_ms,
                            3,
                        )
                        rewritten_timings['enrich_ms'] = round(
                            (time.perf_counter() - enrich_started) * 1000, 3,
                        )
                        return rewritten
                else:
                    preview_task.cancel()
                    await asyncio.gather(preview_task, return_exceptions=True)
                    timings = rewritten.setdefault('timings', {})
                    timings.update({
                        'speculative_tts': 'discarded_text_mismatch',
                        'speculative_tts_started_ms': round(preview_started_ms or 0.0, 3),
                        'rewrite_done_ms': round(rewrite_done_ms, 3),
                    })
            tts_started = time.perf_counter()
            synthesized = await self.providers.synthesize(rewritten, options, audio_dir)
            synthesized_timings = ensure_timing(synthesized.get('timings'))
            synthesized['timings'] = synthesized_timings
            synthesized_timings['tts_ms'] = round(
                (time.perf_counter() - tts_started) * 1000, 3,
            )
            synthesized_timings['enrich_ms'] = round(
                (time.perf_counter() - enrich_started) * 1000, 3,
            )
            return synthesized
        except asyncio.CancelledError:
            if preview_task is not None and not preview_task.done():
                preview_task.cancel()
                await asyncio.gather(preview_task, return_exceptions=True)
            raise
        except Exception:
            if preview_task is not None and not preview_task.done():
                preview_task.cancel()
                await asyncio.gather(preview_task, return_exceptions=True)
            raise

    def _candidate_setting(self, name, default):
        value = getattr(self.settings, name, default)
        return int(value)

    @staticmethod
    def _safe_error(exc):
        message = str(exc)
        return message[:120] if message else '候选生成失败'

    @staticmethod
    def _hold_without_provider(output, status, error):
        original = output.get('recognized_text', output.get('generated_sentence', ''))
        output.update({
            'generated_sentence': original,
            'rewrite_action': 'hold',
            'rewrite_status': status,
            'rewrite_verified': False,
            'fallback_safe': False,
            'rewrite_error': error,
            'audio_url': None,
            'audio_filename': None,
            'audio_error': '证据不足，跳过语音合成',
        })
        output.pop('_ctc_evidence', None)
        return output

    @staticmethod
    def _sample_images(images, limit):
        if len(images) <= limit:
            return images
        indices = [round(i * (len(images) - 1) / (limit - 1)) for i in range(limit)]
        return [images[index] for index in indices]

    async def close(self):
        for model in (self._emotion, self._sign):
            close = getattr(model, 'close', None)
            if close:
                close()
        self._emotion = self._sign = None
        if self.providers is not None:
            await self.providers.close()
        self._started = False
        self._status = {
            'ready': False,
            'readiness': dict(self._readiness),
            'models': {},
            'worker': {'state': 'closed'},
        }


async def run_pipeline(pipeline, frames, options):
    return await asyncio.to_thread(pipeline.run, frames, options)
