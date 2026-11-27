"""Offline CPU TTS. Emotion profiles are DSP approximations, not native emo."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deps'))
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import sherpa_onnx
from preflight import ensure_cpu_window

SCHEMA = 'simple_emotional_tts.mixed_receipt.v1'
PROFILES = {
    'normal': {'speed': 1.0, 'pitch_semitones': 0.0, 'gain_db': 0.0},
    'happy': {'speed': 1.15, 'pitch_semitones': 1.5, 'gain_db': 1.0},
    'sad': {'speed': 0.82, 'pitch_semitones': -1.5, 'gain_db': -2.0},
    'angry': {'speed': 1.10, 'pitch_semitones': 0.8, 'gain_db': 2.5},
}

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()

def encode_wav(samples, rate):
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes())
    return stream.getvalue()

class SimpleTtsBackend:
    def __init__(self, model_dir=None, threads=2, sid=21):
        self.model_dir = Path(model_dir or ROOT / 'models/vits-icefall-zh-aishell3')
        self.threads, self.sid = threads, sid
        if threads not in (1, 2):
            raise ValueError('CPU threads must be 1 or 2')
        self.model = next(self.model_dir.glob('*.onnx'))
        self.model_hash = sha(self.model)
        start = time.perf_counter()
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(self.model), lexicon=str(self.model_dir / 'lexicon.txt'),
                    tokens=str(self.model_dir / 'tokens.txt')),
                provider='cpu', num_threads=threads, debug=False),
            rule_fsts=','.join(str(self.model_dir / name) for name in ('phone.fst', 'date.fst', 'number.fst')),
            max_num_sentences=1)
        if not config.validate():
            raise RuntimeError('invalid offline assets/configuration')
        self.tts = sherpa_onnx.OfflineTts(config)
        self.load_wall_ms = (time.perf_counter() - start) * 1000
        self.last_receipt = None
        self.source = 'https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models'
        self.license = {
            'runtime': 'Apache-2.0',
            'training_code': 'Apache-2.0 (icefall)',
            'dataset': 'Apache-2.0 (AISHELL-3, OpenSLR93)',
            'weights': 'release bundle has no separate model card; specific weight license not explicitly bundled',
            'sources': ['https://www.openslr.org/93/', 'https://github.com/k2-fsa/icefall/blob/master/LICENSE'],
        }
        if 'piper' in self.model_dir.name:
            self.license['dataset'] = 'Non-commercial use (BZNSYP; bundled MODEL_CARD)'
            self.license['weights'] = 'See bundled MODEL_CARD; non-commercial dataset restriction retained'

    def status(self):
        return {'ready': True, 'schema': SCHEMA, 'compute_policy': 'mixed',
                'model_forward_on_cpu': True, 'device': 'CPU', 'backend': 'sherpa-onnx-vits-dsp',
                'native_emotion_conditioning': False, 'model_sha256': self.model_hash,
                'load_wall_ms': self.load_wall_ms}

    def synthesize(self, text, *, emotion='normal', voice='default', response_format='wav'):
        if emotion not in PROFILES:
            raise ValueError('invalid emotion')
        if response_format != 'wav':
            raise ValueError('this experimental adapter supports real WAV only')
        if not isinstance(text, str) or not text.strip() or len(text) > 256:
            raise ValueError('text must contain 1..256 characters')
        resources = ensure_cpu_window()
        start = time.perf_counter()
        cpu_start = time.process_time()
        profile = PROFILES[emotion]
        ratio = 2 ** (profile['pitch_semitones'] / 12)
        gen = sherpa_onnx.GenerationConfig()
        gen.sid = self.sid
        # The final resampling raises pitch and changes duration. Compensating
        # the model duration keeps the intended final speaking speed.
        gen.speed = profile['speed'] / ratio
        first_chunk_ms = None
        def callback(samples, progress):
            nonlocal first_chunk_ms
            if len(samples) and first_chunk_ms is None:
                first_chunk_ms = (time.perf_counter() - start) * 1000
            return 1
        audio = self.tts.generate(text, gen, callback=callback)
        model_ms = (time.perf_counter() - start) * 1000
        samples = np.asarray(audio.samples, dtype=np.float32)
        if not len(samples) or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-5:
            raise RuntimeError('empty, nonfinite or silent model output')
        dsp_start = time.perf_counter()
        if abs(ratio - 1) > 1e-6:
            positions = np.arange(max(1, int(round(len(samples) / ratio))), dtype=np.float64) * ratio
            samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
        samples *= 10 ** (profile['gain_db'] / 20)
        # A limiter prevents invalid clipping while preserving relative gain.
        peak = float(np.max(np.abs(samples)))
        limiter_gain = min(1., .98 / peak)
        samples *= limiter_gain
        dsp_ms = (time.perf_counter() - dsp_start) * 1000
        encode_start = time.perf_counter()
        wav = encode_wav(samples, audio.sample_rate)
        encode_ms = (time.perf_counter() - encode_start) * 1000
        wall_ms = (time.perf_counter() - start) * 1000
        cpu_ms = (time.process_time() - cpu_start) * 1000
        duration = len(samples) / audio.sample_rate
        self.last_receipt = {
            'schema': SCHEMA, 'compute_policy': 'mixed', 'model_forward_on_cpu': True,
            'device': 'CPU', 'backend': 'sherpa-onnx-vits-dsp',
            'model_sha256': self.model_hash,
            'text': text, 'emotion': emotion, 'voice': voice, 'emotion_control': 'speed_pitch_gain_dsp',
            'native_emotion_conditioning': False, 'quality_validated': False,
            'stages': [
                {'role': 'text_acoustic_vocoder', 'device': 'CPU', 'neural_forward': True,
                 'model_path': str(self.model), 'model_sha256': self.model_hash, 'threads': self.threads,
                 'wall_ms': model_ms, 'timing_scope': 'sherpa generate including tokenizer and all ONNX forward'},
                {'role': 'emotion_dsp', 'device': 'CPU', 'neural_forward': False, 'wall_ms': dsp_ms,
                 'parameters': profile, 'limiter_gain': limiter_gain, 'model_speed': gen.speed},
                {'role': 'wav_encode', 'device': 'CPU', 'neural_forward': False, 'wall_ms': encode_ms}],
            'model': {'identity': self.model_dir.name, 'sha256': self.model_hash,
                      'source': self.source, 'license': self.license, 'speaker_id': self.sid},
            'audio': {'format': 'wav', 'sha256': hashlib.sha256(wav).hexdigest(),
                      'sample_rate': audio.sample_rate, 'channels': 1, 'sample_count': len(samples),
                      'duration_seconds': duration, 'rms': float(np.sqrt(np.mean(samples ** 2))),
                      'peak': float(np.max(np.abs(samples))), 'bytes': len(wav)},
            'timing': {'wall_ms': wall_ms, 'model_load_ms': self.load_wall_ms,
                       'first_model_chunk_ms': first_chunk_ms, 'first_playable_audio_ms': wall_ms,
                       'process_cpu_ms': cpu_ms, 'process_cpu_percent_one_core': cpu_ms / wall_ms * 100,
                       'rtf': wall_ms / 1000 / duration, 'cache_hit': False},
            'resources_before': resources,
        }
        return wav

def save_sample(backend, text, emotion, destination, play=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    wav = backend.synthesize(text, emotion=emotion)
    destination.write_bytes(wav)
    receipt = backend.last_receipt
    receipt['audio']['path'] = str(destination)
    receipt['timing']['wall_through_file_ms'] = (time.perf_counter() - start) * 1000
    if play:
        play_start = time.perf_counter()
        result = subprocess.run(['aplay', '-D', 'plughw:0,0', '-q', str(destination)], capture_output=True, text=True, timeout=30)
        receipt['playback'] = {'device': 'ALSA plughw:0,0', 'exit_code': result.returncode,
                               'wall_ms': (time.perf_counter() - play_start) * 1000,
                               'stderr': result.stderr, 'audible_quality_verified': False}
    destination.with_suffix('.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'text': text, 'emotion': emotion, 'wav': str(destination),
                      'wall_ms': receipt['timing']['wall_ms'], 'rtf': receipt['timing']['rtf'],
                      'playback': receipt.get('playback')}, ensure_ascii=False), flush=True)
    return receipt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--text', default='你好')
    parser.add_argument('--emotion', choices=PROFILES, default='normal')
    parser.add_argument('--wav-out', type=Path, default=ROOT / 'evidence/first_nihao.wav')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--sid', type=int, default=21)
    parser.add_argument('--play', action='store_true')
    parser.add_argument('--matrix', action='store_true')
    args = parser.parse_args()
    ensure_cpu_window()
    backend = SimpleTtsBackend(args.model_dir, args.threads, args.sid)
    if args.matrix:
        records = []
        for slug, text in [('nihao', '你好'), ('woquxuexiao', '我去学校')]:
            for emotion in PROFILES:
                records.append(save_sample(backend, text, emotion, args.wav_out.parent / f'{slug}_{emotion}.wav', args.play))
        (args.wav_out.parent / 'matrix.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    else:
        save_sample(backend, args.text, args.emotion, args.wav_out, args.play)

if __name__ == '__main__':
    main()
