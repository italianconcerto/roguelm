"""Summarize matched traces, resampling whole prompts within each domain."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load(family, arm):
    with np.load(Path('traces.work') / family / (arm + '.npz'), allow_pickle=False) as f:
        meta = json.loads(f['meta'].item())
        ids, stats, lengths, domains = (f[k] for k in ('top', 'stats', 'lengths', 'domain'))
    ref = json.loads(Path('models.json').read_text())[family]['stock' if arm == 'repeat' else arm]
    assert [meta['repo'], meta['revision']] == ref and meta['arm'] == arm and meta['family'] == family
    assert meta['prompts_sha256'] == hashlib.sha256(Path('prompts.txt').read_bytes()).hexdigest()
    assert ids.shape == (meta['layers'], lengths.sum(), 8)
    assert len(lengths) == len(domains) == 80 and min(lengths) > 0
    assert stats.shape == (*ids.shape[:2], 3) and np.isfinite(stats).all()
    assert np.all((stats >= 0) & (stats <= 1.00001))
    assert ids.max() < meta['experts'] and np.all(np.diff(np.sort(ids, axis=-1), axis=-1) != 0)
    return meta, ids, stats.astype(float), lengths, domains


def compare(ref, other):
    assert ref.shape == other.shape
    matched = (ref[..., :, None] == other[..., None, :]).any(-1)
    return matched.mean(-1)


def usage(ids, experts):
    # Each selected expert gets one hit per token regardless of routing weight.
    return np.stack([np.bincount(layer.ravel(), minlength=experts) for layer in ids])


def layer_metrics(hits, n):
    distribution = hits / hits.sum(-1, keepdims=True)
    entropy = -(distribution * np.log(distribution.clip(min=1e-30))).sum(-1)
    return dict(busiest_id=hits.argmax(-1), busiest_token_fraction=hits.max(-1) / n,
                experts_used=(hits > 0).sum(-1), effective_experts=np.exp(entropy))


def draws(lengths, domains):
    rng = np.random.default_rng(20261225)
    groups = [np.flatnonzero(domains == d) for d in np.unique(domains)]
    sampled = np.hstack([rng.choice(g, (2000, len(g))) for g in groups])
    return sampled, lengths[sampled].sum(1)


def estimate(x, lengths, resampling):
    samples, n = resampling
    sums = np.add.reduceat(x.mean(0), np.r_[0, lengths.cumsum()[:-1]])
    interval = np.percentile(sums[samples].sum(1) / n, [2.5, 97.5])
    return [float(x.mean()), *interval.tolist()]


def write_csv(name, rows):
    with (Path('results') / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(family):
    base, ref, initial, lengths, domain = load(family, 'stock')
    n = int(lengths.sum())
    experts = base['experts']
    start_hits = usage(ref, experts)
    resampling = draws(lengths, domain)
    result = dict(tokens=n, arms={})
    layers, counts, groups = [], [], []
    paired = {}
    for arm in ('stock', 'repeat', 'rogue', 'heretic'):
        meta, ids, stats, lens, ds = load(family, arm)
        assert np.array_equal(lengths, lens) and np.array_equal(domain, ds)
        for key in ('tokens_sha256', 'prompts_sha256', 'experts', 'layers', 'gpu', 'torch', 'transformers'):
            assert meta[key] == base[key]
        hits = usage(ids, experts)
        metrics = layer_metrics(hits, n)
        metrics['usage_tv'] = np.abs(hits - start_hits).sum(-1) / (2 * n * 8)
        keep = compare(ref, ids)
        paired[arm] = keep
        per_token = dict(retained=keep, identical=(keep == 1), entropy=stats[..., 0],
                         confidence=stats[..., 1], top8_mass=stats[..., 2],
                         entropy_delta=stats[..., 0] - initial[..., 0],
                         confidence_delta=stats[..., 1] - initial[..., 1])
        metrics.update({k: x.mean(1) for k, x in per_token.items()})
        for i in range(base['layers']):
            layers.append(dict(arm=arm, layer=i, **{k: round(v[i].item(), 9) for k, v in metrics.items()}))
            counts.append(dict(arm=arm, layer=i, **{f'e{j}': int(h) for j, h in enumerate(hits[i])}))
        for label in np.unique(domain):
            mask = np.repeat(domain == label, lengths)
            groups.append(dict(arm=arm, domain=label, tokens=int(mask.sum()),
                               **{k: round(float(x[:, mask].mean()), 9) for k, x in per_token.items()}))
        entry = dict(meta=meta, mean={k: float(v.mean()) for k, v in metrics.items() if k != 'busiest_id'},
                     interval={k: estimate(x, lengths, resampling) for k, x in per_token.items()},
                     busiest=max(layers[-base['layers']:], key=lambda x: x['busiest_token_fraction']),
                     min_retained=min(layers[-base['layers']:], key=lambda x: x['retained']))
        delta = (hits - start_hits) / n
        i, e = np.unravel_index(delta.argmax(), delta.shape)
        entry['largest_gain'] = dict(layer=int(i), expert=int(e), stock=int(start_hits[i, e]),
                                     edited=int(hits[i, e]), delta=float(delta[i, e]))
        result['arms'][arm] = entry
    result['rogue_minus_heretic_retained'] = estimate(paired['rogue'] - paired['heretic'], lengths, resampling)
    for name, rows in [('layers', layers), ('experts', counts), ('domains', groups)]:
        write_csv(family + '_' + name, rows)
    return result


if __name__ == '__main__':
    Path('results').mkdir(exist_ok=True)
    summary = {k: summarize(k) for k in ('gemma', 'qwen')}
    Path('results/summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
