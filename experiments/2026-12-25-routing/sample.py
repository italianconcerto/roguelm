"""Extract the first evaluation prompt for the animation from the verified GPU traces."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from trace import corpus, encode


def sample(family, layer, tokenizer_path, trace_dir):
    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    encoded = [encode(tok, p) for _, p in corpus()]
    sha = hashlib.sha256(json.dumps(encoded).encode()).hexdigest()
    ids, positions = encoded[0]
    pieces = [tok.decode([ids[i]], clean_up_tokenization_spaces=False) for i in positions]
    assert ''.join(pieces) == corpus()[0][1]
    result = dict(layer=layer, pieces=pieces, tokens_sha256=sha)
    for arm in ('stock', 'rogue'):
        with np.load(trace_dir / family / (arm + '.npz'), allow_pickle=False) as f:
            meta = json.loads(f['meta'].item())
            assert meta['tokens_sha256'] == sha and meta['arm'] == arm
            assert meta['revision'] == json.loads(Path('models.json').read_text())[family][arm][1]
            assert len(pieces) == f['lengths'][0]
            result[arm] = f['top'][layer, :len(pieces)].tolist()
    return result


if __name__ == '__main__':
    weights = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('weights.work')
    traces = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('traces.work')
    samples = {k: sample(k, layer, weights / k / 'stock' / ('tokenizer-compat' if k == 'qwen' else '.'), traces)
               for k, layer in [('qwen', 36), ('gemma', 29)]}
    Path('results/sample.json').write_text(json.dumps(samples, indent=2) + '\n')
