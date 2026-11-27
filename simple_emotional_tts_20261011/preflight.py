"""Read-only resource checks; never touches ACL or changes services."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

_root = Path(__file__).resolve().parent
_deps = _root / 'deps'
if _deps.is_dir():
    sys.path.insert(0, str(_deps))


def snapshot():
    info = {'machine': os.uname().machine if hasattr(os, 'uname') else 'windows',
            'cpu_count': os.cpu_count(), 'disk_free_bytes': shutil.disk_usage(Path(__file__).parent).free}
    if Path('/proc/meminfo').exists():
        mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        info['mem_available_kib'] = int(mem['MemAvailable'].split()[0])
        info['load_average'] = os.getloadavg()
        processes = subprocess.run(['ps', '-eo', 'pid,pcpu,pmem,comm,args'], capture_output=True, text=True, check=True).stdout
        info['heavy_compilers'] = [line for line in processes.splitlines()
                                   if any(name in line.split()[3:4] for name in ('atc', 'atc.bin', 'ccec', 'cc1plus'))]
        info['production_processes'] = [line for line in processes.splitlines()
                                        if any(name in line for name in ('uvicorn', 'signserver.main'))]
    info['modules'] = {name: bool(importlib.util.find_spec(name)) for name in ['sherpa_onnx', 'numpy', 'scipy']}
    return info


def ensure_cpu_window():
    info = snapshot()
    if info.get('heavy_compilers'):
        raise RuntimeError('ATC/compiler is active; CPU benchmarking refused')
    if info.get('mem_available_kib', 4_000_000) < 1_000_000:
        raise RuntimeError('Less than 1 GB available RAM; CPU benchmarking refused')
    return info


if __name__ == '__main__':
    print(json.dumps(snapshot(), ensure_ascii=False, indent=2))
