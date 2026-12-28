"""Measure actual MoE selections on the user span of identical chat prefills."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer


def corpus():
    rows = []
    for line in Path('prompts.txt').read_text().splitlines():
        if line.startswith('['):
            domain = line[1:-1]
        elif line:
            rows.append((domain, line))
    assert len(set(q for _, q in rows)) == len(rows) == 80
    return rows


def encode(tok, prompt):
    chat = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    assert chat.count(prompt) == 1
    start = chat.index(prompt)
    end = start + len(prompt)
    data = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    positions = [i for i, (a, b) in enumerate(data.offset_mapping) if start <= a < b <= end]
    assert positions and positions == list(range(positions[0], positions[-1] + 1))
    return data.input_ids, positions


@torch.inference_mode()
def measure(family, arm):
    assert torch.cuda.is_available()
    torch.manual_seed(17)
    repo, rev = json.loads(Path('models.json').read_text())[family][arm]
    root = Path('weights.work') / family
    path = root / arm
    assert (path / 'ready').read_text() == rev
    tok = AutoTokenizer.from_pretrained(root / 'stock' / ('tokenizer-compat' if family == 'qwen' else '.'),
                                        local_files_only=True)
    rows = corpus()
    encoded = [encode(tok, prompt) for _, prompt in rows]
    digest = hashlib.sha256(json.dumps(encoded).encode()).hexdigest()
    print(family, arm, digest, sum(len(p) for _, p in encoded), flush=True)
    model, info = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16, device_map='cuda:0',
        use_kernels=False, output_loading_info=True, attn_implementation='sdpa')
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(key):
            raise ValueError((key, list(info[key])[:5]))
    model.eval()
    layers = model.model.language_model.layers
    count, experts = {'gemma': (30, 128), 'qwen': (40, 256)}[family]
    assert len(layers) == count
    observed = {}

    def record(layer):
        def hook(module, inputs, output):
            values, _, top = output
            values = values.reshape(-1, experts).float()
            probs = values if family == 'gemma' else values.softmax(-1)
            assert layer not in observed and top.shape[-1] == 8
            observed[layer] = (probs, top.reshape(-1, 8))
        return hook

    router_hash = hashlib.sha256()
    for i, layer in enumerate(layers):
        router = layer.router if family == 'gemma' else layer.mlp.gate
        for param in router.parameters():
            router_hash.update(param.detach().view(torch.uint8).cpu().numpy().tobytes())
        router.register_forward_hook(record(i))

    def forward(pair):
        ids, positions = pair
        observed.clear()
        x = torch.tensor([ids], device='cuda')
        sel = torch.tensor(positions, device='cuda')
        model(input_ids=x, use_cache=False, logits_to_keep=1)
        assert sorted(observed) == list(range(count))
        probs, top = (torch.stack([observed[i][j] for i in range(count)]) for j in (0, 1))
        assert probs.shape == (count, len(ids), experts) and top.shape == (count, len(ids), 8)
        probs, top = probs[:, sel], top[:, sel]
        weights = probs.gather(-1, top)
        if not (torch.allclose(probs.sum(-1), torch.ones_like(probs[..., 0]), atol=1e-5)
                and torch.allclose(weights.sort(-1).values, probs.topk(8).values.sort(-1).values)
                and (top.sort(-1).values.diff(dim=-1) > 0).all()):
            raise ValueError('Router probabilities and selected experts disagree')
        entropy = torch.special.entr(probs).sum(-1) / np.log(experts)
        stats = torch.stack([entropy, weights.max(-1).values, weights.sum(-1)], -1)
        assert torch.isfinite(stats).all()
        return top.byte().cpu().numpy(), stats.cpu().numpy()

    tic = time.monotonic()
    runs = ['stock', 'repeat'] if arm == 'stock' else [arm]
    for name in runs:
        output = Path('traces.work') / family
        output.mkdir(exist_ok=True, parents=True)
        selections, values = [], []
        for j, pair in enumerate(encoded):
            top, stats = forward(pair)
            selections.append(top)
            values.append(stats)
            if (j + 1) % 10 == 0:
                print(name, j+1, round(time.monotonic() - tic, 1), flush=True)
        meta = dict(family=family, arm=name, repo=repo, revision=rev, tokens_sha256=digest,
                    routers_sha256=router_hash.hexdigest(), experts=experts, layers=count,
                    prompts_sha256=hashlib.sha256(Path('prompts.txt').read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__)
        temp = output / (name + '.tmp.npz')
        np.savez_compressed(temp, top=np.concatenate(selections, 1), stats=np.concatenate(values, 1),
                            lengths=np.array([len(p) for _, p in encoded]), domain=[d for d, _ in rows],
                            meta=json.dumps(meta))
        temp.replace(output / (name + '.npz'))
        print(name, 'saved', flush=True)


if __name__ == '__main__':
    measure(*sys.argv[1:])
