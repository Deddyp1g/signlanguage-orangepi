"""Independent offline HTTP API. It never emits the production NPU receipt."""
from __future__ import annotations
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deps'))
from simple_tts import SCHEMA, SimpleTtsBackend, PROFILES
from emotion_aliases import normalize_emotion
from preflight import ensure_cpu_window

def serve(port, threads, model_dir, sid):
    ensure_cpu_window()
    backend = SimpleTtsBackend(model_dir, threads, sid)
    guard = threading.Lock()
    output = ROOT / 'evidence/api_requests'
    output.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        server_version = 'SimpleEmotionalTts/1'
        def send_json(self, payload, code=200):
            body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ('/health', '/health/ready'):
                self.send_json(backend.status())
            elif self.path.startswith('/receipts/'):
                key = self.path.rsplit('/', 1)[-1]
                if len(key) != 32 or any(c not in '0123456789abcdef' for c in key):
                    self.send_json({'error': 'invalid receipt id'}, 400)
                    return
                path = output / (key + '.json')
                if path.is_file():
                    self.send_json(json.loads(path.read_text(encoding='utf-8')))
                else:
                    self.send_json({'error': 'unknown receipt'}, 404)
            else:
                self.send_json({'error': 'unknown path'}, 404)

        def do_POST(self):
            if self.path not in ('/v1/audio/speech', '/synthesize'):
                self.send_json({'error': 'unknown path'}, 404)
                return
            start = time.perf_counter()
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 2 or length > 16384:
                    raise ValueError('body must be 2..16384 bytes')
                self.connection.settimeout(10)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('body must be a JSON object')
                text = body.get('text', body.get('input'))
                emotion = normalize_emotion(body.get('emotion', 'normal'))
                response_format = body.get('response_format', 'wav')
                if not emotion or emotion not in PROFILES:
                    raise ValueError('unsupported emotion')
                with guard:
                    wav = backend.synthesize(text, emotion=emotion,
                                             voice=body.get('voice', 'default'), response_format=response_format)
                    receipt = json.loads(json.dumps(backend.last_receipt))
                    key = uuid.uuid4().hex
                    wav_path = output / (key + '.wav')
                    wav_path.write_bytes(wav)
                    receipt['audio']['path'] = str(wav_path)
                    receipt['request_id'] = key
                    receipt['timing']['http_handler_wall_ms'] = (time.perf_counter() - start) * 1000
                    (output / (key + '.json')).write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
                if self.path == '/synthesize':
                    self.send_json({'receipt': receipt, 'wav_base64': base64.b64encode(wav).decode('ascii')})
                else:
                    self.send_response(200)
                    self.send_header('Content-Type', 'audio/wav')
                    self.send_header('Content-Length', str(len(wav)))
                    # The controller validates this independent mixed-compute
                    # receipt. It deliberately carries model_forward_on_cpu=true
                    # so the response cannot be mistaken for the NPU-only TTS.
                    receipt_header = base64.b64encode(
                        json.dumps(receipt, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
                    ).decode('ascii')
                    self.send_header('X-TTS-Receipt', receipt_header)
                    self.send_header('X-TTS-Receipt-Schema', SCHEMA)
                    self.send_header('X-TTS-Receipt-Id', key)
                    self.send_header('X-TTS-Compute-Policy', 'mixed')
                    self.send_header('X-TTS-Model-Forward-On-CPU', 'true')
                    self.end_headers()
                    self.wfile.write(wav)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json({'error': str(error)}, 400)
            except Exception as error:
                self.send_json({'error': type(error).__name__, 'detail': str(error)}, 503)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    print(json.dumps({'listen': f'http://127.0.0.1:{port}', **backend.status()}), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=18012)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--sid', type=int, default=21)
    parser.add_argument('--daemon', action='store_true')
    args = parser.parse_args()
    if args.daemon:
        output = ROOT / 'evidence'
        output.mkdir(exist_ok=True)
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--port', str(args.port),
                   '--threads', str(args.threads), '--sid', str(args.sid)]
        if args.model_dir:
            command += ['--model-dir', str(args.model_dir)]
        with (output / 'api.log').open('ab') as log, open(os.devnull, 'rb') as null:
            proc = subprocess.Popen(command, stdin=null, stdout=log, stderr=log,
                                    close_fds=True, start_new_session=True, cwd=ROOT)
        (output / 'api.pid').write_text(str(proc.pid), encoding='ascii')
        print(json.dumps({'pid': proc.pid, 'port': args.port}))
    else:
        serve(args.port, args.threads, args.model_dir, args.sid)

if __name__ == '__main__':
    main()
