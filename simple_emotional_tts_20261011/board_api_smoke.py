import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parent
out = root / 'evidence/api_requests'
out.mkdir(parents=True, exist_ok=True)
payload = json.dumps({'text': '你好', 'emotion': 'happy', 'response_format': 'wav'}, ensure_ascii=False).encode()
started = time.perf_counter()
request = Request('http://127.0.0.1:18012/v1/audio/speech', data=payload,
                  headers={'Content-Type': 'application/json'})
with urlopen(request, timeout=20) as response:
    wav = response.read()
    headers = dict(response.headers.items())
http_wall_ms = (time.perf_counter() - started) * 1000
request_id = headers['X-TTS-Receipt-Id']
(out / (request_id + '.wav')).write_bytes(wav)
with urlopen('http://127.0.0.1:18012/receipts/' + request_id, timeout=10) as response:
    receipt = json.load(response)
receipt['timing']['client_http_wall_ms'] = http_wall_ms
(out / (request_id + '.json')).write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'request_id': request_id, 'http_wall_ms': http_wall_ms,
                  'status': headers.get('X-TTS-Compute-Policy'),
                  'receipt_schema': receipt.get('schema'),
                  'model_forward_on_cpu': receipt.get('model_forward_on_cpu'),
                  'wav_bytes': len(wav), 'receipt_wall_ms': receipt['timing']['wall_ms'],
                  'rtf': receipt['timing']['rtf']}, ensure_ascii=False))
