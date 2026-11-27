import json
from pathlib import Path
import subprocess
import time
import wave

root = Path(__file__).resolve().parent
target = root / 'evidence/first_nihao.wav'
with wave.open(str(target), 'rb') as wav:
    duration = wav.getnframes() / wav.getframerate()
rows = []
for device in ('hw:0,0', 'plughw:0,0'):
    started = time.perf_counter()
    result = subprocess.run(['aplay', '-D', device, '-q', str(target)], capture_output=True, text=True)
    rows.append({'device': device, 'exit_code': result.returncode,
                 'wall_ms': (time.perf_counter() - started) * 1000,
                 'wav_duration_s': duration, 'stderr': result.stderr})
result = {'schema': 'simple_emotional_tts.playback_receipt.v1', 'wav': str(target), 'checks': rows,
          'complete_playback_proven': any(r['exit_code'] == 0 and r['wall_ms'] >= duration * 900 for r in rows)}
(root / 'evidence/playback_check.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
