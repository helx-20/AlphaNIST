"""Numpy reproduction of the two projections and the single-block error tradeoff."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from informative_groups import HISTORY, GROUPS, REST, COLUMNS, NAMES, TASKS

SEED, DRAWS = 8426001, 10000
PIN = '199740b59c70af6344811427652a71ec6e4beceb650dda5bebb4f268a755dca1'
AXES = ('raw', 'scaled')
DROP = ('low', 'ordinary')
ITEMS = tuple(f'{name}.{axis}' for name in NAMES for axis in AXES) + tuple(
    f'mse.{name}.{axis}' for name in DROP for axis in AXES)


def read(path, pin):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(path.name)
    return json.loads(data)


def check_rows(a):
    assert a.shape[1:] == (len(GROUPS), len(COLUMNS)) and np.isfinite(a).all()
    assert (a[:, :, :6] >= 0.).all() and (a[:, :, 8:] >= 0.).all()
    assert (a[:, :, :2] == np.floor(a[:, :, :2])).all()
    assert (a[:, :, 0] <= a[:, :, 1]).all() and (a[:, :, 1] <= 350*a[:, :, 0]).all()
    assert (a[:, :, 8:] <= a[:, :, 4:6]*(1.+1.e-9)+1.e-8).all()
    assert (a[:, :, 6:8]**2 <= a[:, :, :1]*a[:, :, 8:]*(1.+1.e-9)+1.e-8).all()
    assert (a[:, 0, 0] > 0.).all()
    for name, parts in [('all', HISTORY), ('all', ('success', 'safety', 'timeout')),
                        ('low_success', REST)]:
        index = [GROUPS.index(k) for k in parts]
        np.testing.assert_allclose(a[:, index].sum(1), a[:, GROUPS.index(name)], rtol=1.e-10, atol=1.e-7)
    assert (a[:, 3, 0] <= np.minimum(a[:, 2, 0], a[:, 1, 0])).all()


def ledger(root, data, name):
    parent, desc = data['files'][name]
    m = read(root/f'mirror{name}76formal.json', parent)
    d = read(root/f'failure{name}81formal.json', desc)
    assert d['mirror'] == parent and d['policy'] == m['policy'] == data['actor']
    assert d['center'] == m['center']['sha'] == data['center']
    assert m['actual'] == data['sources'][name]
    assert m['count'] == len(d['rows']) == 96
    z = data[name]
    rows, tasks = np.asarray(z['rows']), np.asarray(z['by_task'])
    assert len(rows) == 96 and len(tasks) == 5 and max(z['max_error']) < 1.e-7
    check_rows(rows)
    check_rows(tasks)
    np.testing.assert_allclose(tasks.sum(0), rows.sum(0), rtol=1.e-10, atol=1.e-7)
    for k, label in enumerate(('success', 'safety', 'timeout')):
        old = np.array([v['counts'][k] for v in d['rows']])
        np.testing.assert_allclose(rows[:, GROUPS.index(label), :6],
                                   old[:, [0, 1, 2, 3, 9, 10]], rtol=1.e-10, atol=1.e-7)
    pool, pair = np.array(z['pool']), np.array(z['ac'])
    assert pool.shape == (7, 6) and pair.shape == (7, 9)
    for table in (pool, pair):
        assert np.isfinite(table).all() and (table >= 0.).all()
        np.testing.assert_allclose(table[1:].sum(0), table[0], rtol=1.e-10, atol=1.e-7)
    np.testing.assert_allclose(pair[:, 2:6].sum(1), pair[:, 0])
    np.testing.assert_allclose(pool[:, 4]+pool[:, 5], pool[:, 3])
    assert pair[0, 0] == m['detail']['union'] and pool[0, 0] == m['detail']['openings']
    assert rows[:, 0, 0].sum() == m['detail']['reference']
    old = np.array([v['pool'] for v in d['rows']]).sum(0)
    np.testing.assert_allclose(pool[0], [old[:, 0].sum(), old[:, 2].sum(), old[1:, 0].sum(),
                                        old[1:, 2].sum(), old[1, 2], old[2, 2]], rtol=1.e-10, atol=1.e-7)
    return rows


def read_all(root):
    data = read(root/'infoSums84.json', PIN)
    assert data['registered'] == 'ea248e4' and data['starts'] == 416
    assert tuple(data['groups']) == GROUPS and tuple(data['tasks']) == TASKS
    assert tuple(data['fields']) == COLUMNS and tuple(data['history']) == ('all',)+HISTORY
    assert np.asarray(data['cuts']['histogram']).sum() == 262144
    for name in ('ten', 'slot'):
        ledger(root, data, name)
    return data


def features(rows):
    names = [GROUPS.index(label) for label in NAMES]
    sizes = rows[:, 0, 0]
    sums = rows[:, names, 6:8]
    assert (sizes > 0).all() and len(sizes) > 1
    scores = sums/sizes[:, None, None]
    x = scores[:, 0:1, :]
    d = scores[:, [NAMES.index(k) for k in DROP], :]
    return sizes, sums.reshape(len(sizes), -1), d.reshape(len(sizes), -1), np.tile(x[:, 0], (1, len(DROP)))


def estimates(features, counts):
    n, sums, d, x = features
    b = counts.sum(1)[:, None]
    assert (b > 1).all()
    mu = (counts @ sums) / (counts @ n)[:, None]
    cov = (counts @ (d*x) - (counts @ d)*(counts @ x)/b)/(b-1.)
    mse = counts @ (d*d)/b - 2.*cov
    return np.column_stack([mu, mse]), 2.*cov/b


def ordered(d, x):
    assert x.shape == d.shape and x.ndim == 2 and len(x) > 1
    gap = x[:, None, :]-x[None, :, :]
    return ((gap-d[:, None, :])**2-gap**2)[~np.eye(len(x), dtype=bool)].mean(0)


def review(rows):
    f = features(rows)
    n = len(rows)
    point, shift = estimates(f, np.ones((1, n)))
    np.testing.assert_allclose(point[0, -4:], ordered(*f[-2:]), rtol=2.e-11, atol=1.e-10)
    dropped, _ = estimates(f, 1.-np.eye(n))
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, n, (DRAWS, n))
    counts = np.array([np.bincount(t, minlength=n) for t in picks], dtype=float)
    bs, _ = estimates(f, counts)
    err = bs-point
    # For the U-statistic, E*[boot] = point + 2*cov/n. Duplicate sampled
    # indices are different positions and may form a pair. No self-pair of positions.
    err[:, -4:] -= shift
    se = err.std(0, ddof=1)
    assert len(se) == len(ITEMS) == 14 and (se > 0).all() and np.isfinite(err).all()
    critical = np.quantile(np.max(np.abs(err/se), axis=1), .95)
    out = {}
    for j, k in enumerate(ITEMS):
        p = float(point[0, j])
        e = float(se[j])
        out[k] = dict(value=p, se=e, joint=[p-critical*e, p+critical*e],
                      loo=[dropped[:, j].min(), dropped[:, j].max()])
    return dict(seed=SEED, draws=DRAWS, critical=critical, mse_center=shift[0].tolist(), items=out)


def inspect(root):
    data = read_all(root)
    ten = np.array(data['ten']['rows'])
    slot = np.array(data['slot']['rows'])
    mean, _ = estimates(features(ten), np.ones((1, len(ten))))
    return dict(source=PIN, ten=dict(zip(ITEMS, mean[0], strict=True)), slot=review(slot))


if __name__ == '__main__':
    print(json.dumps(inspect(Path(sys.argv[1])), allow_nan=False, indent=1))
