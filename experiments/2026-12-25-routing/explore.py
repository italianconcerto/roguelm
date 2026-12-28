"""Build a standalone offline browser for the aggregate CSV files."""
import csv
import json
from pathlib import Path


def data(family):
    def records(kind):
        with Path(f'results/{family}_{kind}.csv').open() as source:
            return list(csv.DictReader(source))
    layers, counts = records('layers'), records('experts')
    out = {}
    for layer, hits in zip(layers, counts, strict=True):
        arm = layer.pop('arm')
        assert hits.pop('arm') == arm
        assert layer.pop('layer') == hits.pop('layer') == str(len(out.setdefault(arm, [])))
        out[arm].append(dict(**{k: float(v) for k, v in layer.items()}, hits=list(map(int, hits.values()))))
    return out


if __name__ == '__main__':
    payload = json.dumps({k: data(k) for k in ['gemma', 'qwen']}, separators=(',', ':'))
    template = Path('explore.template.html').read_text()
    Path('results/routing.html').write_text(template.replace('/*DATA*/', payload))
