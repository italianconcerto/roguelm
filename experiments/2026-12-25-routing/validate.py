"""Cross-check the exported tables from binary expert membership masks."""
import csv
import json
from pathlib import Path

import numpy as np

from summarize import load


def validate(family, result):
    with open(f'results/{family}_layers.csv') as f:
        layers = list(csv.DictReader(f))
    with open(f'results/{family}_experts.csv') as f:
        counts = list(csv.DictReader(f))
    assert len(layers) == len(counts) == 4 * result['arms']['stock']['meta']['layers']
    for arm in ('stock', 'repeat', 'rogue', 'heretic'):
        meta, ids, stats, lengths, domains = load(family, arm)
        entry = result['arms'][arm]
        assert meta == entry['meta'] and lengths.sum() == result['tokens']
        assert np.all(np.unique(domains, return_counts=True)[1] == 10)
        mask = np.zeros((*ids.shape[:2], meta['experts']), dtype=bool)
        np.put_along_axis(mask, ids.astype(int), True, axis=2)
        assert np.all(mask.sum(2) == 8)
        if arm == 'stock':
            base = mask
            baseline = stats
        if arm == 'repeat':
            assert np.array_equal(mask, base) and np.array_equal(stats, baseline)
        fractions = (mask & base).sum(2) / 8
        assert np.isclose(fractions.mean(), entry['mean']['retained'])
        assert np.isclose((fractions == 1).mean(), entry['mean']['identical'])
        here = [r for r in layers if r['arm'] == arm]
        hits = [r for r in counts if r['arm'] == arm]
        for i, (row, experts) in enumerate(zip(here, hits, strict=True)):
            assert i == int(row['layer']) == int(experts['layer'])
            np.testing.assert_array_equal(mask[i].sum(0), [int(experts[f'e{j}']) for j in range(meta['experts'])])
            assert abs(float(row['retained']) - fractions[i].mean()) < 1e-8
            assert abs(float(row['busiest_token_fraction']) - mask[i].mean(0).max()) < 1e-8
        print(family, arm, 'verified', mask.sum(), 'assignments')


if __name__ == '__main__':
    for name, result in json.loads(Path('results/summary.json').read_text()).items():
        validate(name, result)
