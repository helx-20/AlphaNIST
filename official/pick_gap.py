"""Exploratory difference in differences for 3 held model pairs on 5 stable banks."""
import json
from pathlib import Path
import sys

import numpy as np

from probe_stats import intervals
from pick_end_compare import CODES, draw_by_task, index, panel, status
from pick_scaled_panel import inspect, verify

AGES = (86, 88, 90)
NAMES = ('all', 'plug', 'others', 'plugMinusOthers')
SEED = 118690
LEVELS = (1., .6)


def gap(y):
    """Task, age, scale, model -> task, age, scale, comparator."""
    assert y.shape[-4:] == (5, 3, 2, 4) and CODES == ('W','R','P','A')
    assert np.isfinite(y).all()
    v = y.astype(float)
    return v[..., :1] - v[..., 1:]


def contrasts(y):
    d = gap(y)
    z = d[..., 1, :] - d[..., 0, :]
    total, plug, rest = z.mean(-3), z[..., 4, :, :], z[..., :4, :, :].mean(-3)
    result = {}
    for name, values in zip(NAMES, (total, plug, rest, plug-rest), strict=True):
        for j, code in enumerate(CODES[1:]):
            row = values[..., j]
            for i, a in enumerate(AGES):
                result[f'{code}_{name}_{a}'] = row[..., i]
            result[f'{code}_{name}_avg'] = row.mean(-1)
    assert len(result) == 48
    return result


def analyze(y, slots, draws=5000):
    assert y.shape == (*slots.shape, 3, 2, 4) and slots.shape[:2] == (5,5)
    assert np.isin(y, (0,1,2)).all()
    counts = np.stack([(y == k).sum((0,2)) for k in range(3)])
    assert np.all(counts.sum(0) == slots.size//5)
    point = contrasts(counts[0]*(500./slots.size))
    samples = draw_by_task((y == 0).reshape(*slots.shape,24), slots, draws, SEED)
    boot = contrasts(samples.swapaxes(0,1).reshape(draws,5,3,2,4))
    stats = intervals(point, boot, tuple(point))
    return dict(**stats, slots=int(sum(len(np.unique(z)) for bank in slots for z in bank)),
                counts=counts.tolist(), seed=SEED, draws=draws, trials=slots.size,
                ages=AGES, models=CODES, scales=LEVELS)


def collect(root):
    seen, files, data = set(), {}, []
    slots = None
    for a in AGES:
        training, original, slots = index(root, a, files, slots)
        d, low, _ = panel(root, inspect, a, f'pickScaledPoint{a}.json', files, slots)
        verify(d)
        assert d['scale'] == .6 and d['at'] == a*1000
        for code in CODES:
            assert d['training'][d['codes'][code]] == training[code]
            seen.add(training[code]['sha'])
        data.append(np.stack([np.stack([status(v[t]) for t in CODES],axis=-1)
                              for v in (original,low)], axis=-2))
    assert len(seen) == 12 and slots.shape == (5,5,4096)
    rows = np.stack(data, axis=-3)
    out = analyze(rows,slots)
    assert out['slots'] == 37530 and out['trials'] == 102400
    return dict(**out, files=files)


if __name__ == '__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1])), indent=2, allow_nan=False))
