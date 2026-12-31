"""Compare two matched 89–92k training paths without counting them as independent seeds."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import contact_late_panel as orig
import node128_panel as other
from contact_late_panel import f, ARMS, AGES
from probe_stats import intervals
from seven_stats import draw_by_task

SEED = 105128
MEASURES = ('success', 'fewer_force')


def effects(a):
    """The observations have final axes (host, age, arm, outcome)."""
    assert a.shape[-4:] == (2, 4, 4, 2) and ARMS == ('DR', 'A', 'XR', 'XA')
    delta = (a[..., 1, :, :, :] - a[..., 0, :, :, :]).mean(-3)
    res = {'moved_' + m: delta[..., i, 0] for i, m in enumerate(ARMS)}
    for i, name in enumerate(MEASURES):
        dr, a0, xr, xa = np.moveaxis(delta[..., i], -1, 0)
        res[name + '_fixed'] = xr - dr
        res[name + '_dynamic'] = xa - a0
        res[name + '_difference'] = (xa - a0) - (xr - dr)
    assert len(res) == 10
    return res


def overlap(x, slots):
    """Keep age, bank and task separate even when integer slot labels repeat."""
    assert x.shape == (2, 4, 4, *slots.shape) and x.dtype == np.bool_
    n = slots.shape[-1]
    eq = (x[0] & x[1]).sum(axis=(2, 3, 4))
    possible = np.zeros_like(eq)
    for b in range(5):
        for t in range(5):
            u, inv = np.unique(slots[b, t], return_inverse=True)
            counts = np.zeros((2 * 4 * 4, len(u)), dtype=np.int64)
            values = x[:, :, :, b, t, :].reshape(len(counts), n)
            i, j = np.nonzero(values)
            np.add.at(counts, (i, inv[j]), 1)
            possible += counts.reshape(2, 4, 4, -1).min(0).sum(-1)
    left, right = x.sum(axis=(-3, -2, -1))
    assert np.all((eq <= possible) & (possible <= left) & (possible <= right))
    assert np.all(left + right - eq <= slots.size)
    # Same trial, different trials of same slot, unmatched original, unmatched new.
    parts = np.stack((eq, possible - eq, left - possible, right - possible), axis=-1)
    assert np.array_equal(parts[..., :3].sum(-1), left)
    assert np.array_equal(parts[..., [0, 1, 3]].sum(-1), right)
    return parts


def compare(cells, slots, reps=5000):
    assert slots.ndim == 3 and slots.shape[:2] == (5, 5)
    assert cells.shape == (2, 4, 4, *slots.shape)
    assert cells.dtype.kind in 'iu' and cells.min() >= 0 and cells.max() < 6
    failure = cells != 0
    force = (cells >= 1) & (cells <= 3)
    arr = np.stack((~failure, ~force), axis=-1).transpose(3, 4, 5, 0, 1, 2, 6)
    obs = arr.mean((0, 1, 2)) * 100.
    point = effects(obs)
    sample = draw_by_task(arr.reshape(*slots.shape, -1), slots, reps, SEED).mean(0)
    boot = effects(sample.reshape(reps, *obs.shape))
    res = intervals(point, boot, tuple(point))
    parts = {name: overlap(v, slots).tolist() for name, v in [('fail', failure), ('force', force)]}
    return dict(**res, seed=SEED, draws=reps, trials=slots.size, codes=ARMS, ages=AGES,
                failures_and_force=np.stack((failure, force), axis=-1).sum((3, 4, 5)).tolist(),
                **parts)


def match(d, e):
    assert d['at'] == e['at'] and d['scale'] == e['scale'] == 1.
    for key in ('trials', 'slots', 'tasks', 'banks', 'codes', 'ends', 'manifest'):
        assert d[key] == e[key]
    assert tuple(d['codes']) == ARMS and e['runtime'] == 'cu126-warp12'
    for m in ARMS:
        u, v = d['training'][m], e['training'][m]
        for k in ('age', 'parent', 'dataset', 'copies', 'initial_lr', 'initial_risk',
                  'clock', 'entropy_on', 'entropy_off', 'recovery'):
            assert u[k] == v[k]
        assert u['age'] == d['at']
    for x, y in zip(d['records'], e['records'], strict=True):
        assert all(x[k] == y[k] for k in ('bank', 'seed', 'initial', 'slots'))


def read_pair(root, age):
    first, left, ids = orig.collect(root, age)
    second, right, ids2 = other.collect(root, age)
    np.testing.assert_array_equal(ids, ids2)
    match(first, second)
    files = {}
    for tag, d in [('late', first), ('node', second)]:
        p = f'{tag}Point{age}.json'
        assert f.report(p) == json.loads(json.dumps(d))
        files[p] = f.digest(Path(p))
    return np.stack((left, right)), ids, files


def review(root):
    rows, prev, files = [], None, {}
    for age in AGES:
        x, ids, h = read_pair(root, age)
        if prev is not None:
            np.testing.assert_array_equal(ids, prev)
        prev = ids
        rows.append(x)
        files.update(h)
    return dict(files=files, **compare(np.stack(rows, axis=1), prev))


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(review(Path(sys.argv[1])), indent=2, allow_nan=False))
