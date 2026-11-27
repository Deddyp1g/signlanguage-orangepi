"""One-time board-side snapshot and sanitized source export. Never prints secrets."""
import ast
import io
import os
from pathlib import Path
import tarfile

root = Path('/opt/signlanguage-orangepi')
backup = Path('/opt/signlanguage-orangepi-backups/refactor-20260905')
backup.mkdir(parents=True, mode=0o700, exist_ok=True)
snapshot = backup / 'original.tar.gz'
if not snapshot.exists():
    with tarfile.open(snapshot, 'w:gz') as archive:
        archive.add(root, arcname='signversion2')
        archive.add('/etc/systemd/system/signversion2-kiosk.service', arcname='signversion2-kiosk.service')
    snapshot.chmod(0o600)

text = (root / 'text_to_speech.py').read_text()
tree = ast.parse(text)
secrets = {}
replacements = []
lines = text.splitlines(keepends=True)
offsets = [0]
for line in lines:
    offsets.append(offsets[-1] + len(line.encode()))
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == '__init__':
        for arg, value in zip(node.args.args[-len(node.args.defaults):], node.args.defaults):
            env = {'app_id': 'BAIDU_APP_ID', 'api_key': 'BAIDU_API_KEY', 'secret_key': 'BAIDU_SECRET_KEY'}.get(arg.arg)
            if env and isinstance(value, ast.Constant) and isinstance(value.value, str):
                secrets[env] = value.value
                replacements.append((value, 'None'))
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == 'huawei_api_key' for t in node.targets):
        if isinstance(node.value, ast.Constant):
            secrets['HUAWEI_API_KEY'] = node.value.value
            replacements.append((node.value, 'os.getenv("HUAWEI_API_KEY", "")'))

config = Path('/etc/signversion2/credentials.env')
config.parent.mkdir(mode=0o750, exist_ok=True)
if not config.exists():
    fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        for key, value in secrets.items():
            if not value or any(c in value for c in '\n\r"\\'):
                raise ValueError('Unexpected credential format; manual migration required')
            stream.write(f'{key}="{value}"\n')

raw = text.encode()
for node, value in sorted(replacements, key=lambda item: (item[0].lineno, item[0].col_offset), reverse=True):
    start = offsets[node.lineno - 1] + node.col_offset
    end = offsets[node.end_lineno - 1] + node.end_col_offset
    raw = raw[:start] + value.encode() + raw[end:]

excluded = {'model', 'npu_models', 'temp', 'uploads', 'photo', 'root', 'temp_folders', '__pycache__', '.git', 'module'}
with tarfile.open(backup / 'source.tar.gz', 'w:gz') as archive:
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if not path.is_file() or set(rel.parts) & excluded or path.suffix in {'.pyc', '.pth', '.pkl', '.mp3'}:
            continue
        if path.name == 'text_to_speech.py':
            info = tarfile.TarInfo(str(rel))
            info.size = len(raw)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(raw))
        else:
            archive.add(path, arcname=str(rel), recursive=False)
print('Snapshot:', snapshot)
print('Credentials externalized:', sorted(secrets))
print('Sanitized source:', backup / 'source.tar.gz')
