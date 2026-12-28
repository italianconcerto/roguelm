"""Fetch pinned public weights, reusing identical files across checkpoints."""
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

family = sys.argv[1]
seen = {}
for arm, (repo, rev) in json.loads(Path('models.json').read_text())[family].items():
    dest = Path('weights.work') / family / arm
    dest.mkdir(parents=True, exist_ok=True)
    metadata = HfApi().model_info(repo, revision=rev, files_metadata=True)
    assert metadata.sha == rev
    jobs = []
    for item in metadata.siblings:
        name = item.rfilename
        if not (name.endswith('.safetensors') or name in ('config.json', 'model.safetensors.index.json',
                                                         'generation_config.json') or
                (arm == 'stock' and name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                                             'tokenizer-compat/tokenizer.json', 'tokenizer-compat/tokenizer_config.json',
                                             'tokenizer-compat/chat_template.jinja'))):
            continue
        key = item.lfs.sha256 if item.lfs else item.blob_id
        if key in seen and not (dest / name).exists():
            (dest / name).parent.mkdir(exist_ok=True, parents=True)
            os.link(seen[key], dest / name)
        else:
            jobs.append(item)
        seen[key] = dest / name
    size = sum(f.size for f in jobs if not (dest / f.rfilename).exists())
    print(arm, round(size / 1e9, 2), 'GB to fetch', flush=True)
    if size + 8e9 > shutil.disk_usage(dest).free:
        raise RuntimeError('Insufficient disk space')

    def get(f):
        for attempt in range(4):
            try:
                path = hf_hub_download(repo, f.rfilename, revision=rev, local_dir=dest)
                assert Path(path).stat().st_size == f.size
                print(arm, f.rfilename, flush=True)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, jobs))
    (dest / 'ready').write_text(rev)
    print(arm, 'READY', flush=True)
