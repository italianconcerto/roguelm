"""Check the staged distribution without a GPU, network access or model calls."""
import hashlib
import subprocess
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dist = root / 'dist'
wheel, = dist.glob('roguelm-*.whl')
source, = dist.glob('roguelm-*.tar.gz')
with tarfile.open(source) as src:
    assert not any('/launch/' in p or '.sqlite' in p for p in src.getnames())
    assert any(p.endswith('/docs/comparison.png') for p in src.getnames())
    reports = [p for p in src.getnames() if '/experiments/' in p and not p.endswith('/')]
    assert reports and all(p.endswith('/REPORT.md') for p in reports)
    assert not any(p.endswith(('.jsonl', '.tsv')) for p in src.getnames())
with zipfile.ZipFile(wheel) as w:
    md = w.read(next(i for i in w.namelist() if i.endswith('METADATA')))
    version = BytesParser().parsebytes(md)['Version']
    for name in ['cover.png', 'comparison.png']:
        assert f'https://raw.githubusercontent.com/italianconcerto/roguelm/main/docs/{name}' in md.decode()
    assert b'](docs/' not in md and b'](experiments/' not in md
    for p in (root / 'src/rogue').glob('*.py'):
        assert w.read('rogue/' + p.name) == p.read_bytes()
with tempfile.TemporaryDirectory() as work:
    venv = Path(work) / 'test'
    subprocess.run(['uv','venv',venv],check=True)
    subprocess.run(['uv','pip','install','--python',venv/'bin/python','--no-deps',wheel],check=True)
    cli = venv / 'bin/rogue'
    assert subprocess.check_output([cli,'--version'],text=True).strip() == f'rogue {version}'
    for args in ([], *([c] for c in ['eval','abliterate','calibrate','bench','drift','export'])):
        subprocess.run([cli,*args,'--help'],cwd=work,stdout=subprocess.DEVNULL,check=True)
(dist/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n'
                                       for p in [source, wheel]))
print('Archive contents, metadata, CLI help and version verified.')
