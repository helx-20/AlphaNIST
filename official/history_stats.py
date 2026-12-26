"""Frozen, archive-only historical labels and checks of pure rescaling."""
from pathlib import Path
import sys
import json
import numpy as np
from informative_groups import GROUPS
from informative_stats import read, read_all, PIN
from history_groups import SETS, CANDIDATE, CELL, CONTROL

ARCHIVE = '48a773c870d4751e31fc15b29c514b155fb5b7a28b86b9fca8f52fba43b9dc58'
SEED, DRAWS = 8426003, 10000
AXIS = ('success', 'ordinary', 'low', 'smooth')
MOVES = ('fail', 'slow_success', 'projection_raw', 'projection_scaled', 'cost_raw', 'cost_scaled')


def rows(root):
    base = read_all(root)
    extra = read(root/'history84.json', ARCHIVE)
    assert extra['plan'] == 'd062f17' and extra['parent'] == PIN
    assert extra['prior_count'] == base['ten']['pool'][0][0]
    assert tuple(extra['groups']) == SETS and tuple(map(tuple, extra['fields'])) == (CANDIDATE, CELL, CONTROL)
    pop, pool, layer, ref, mass, common = (np.asarray(extra[z]) for z in
                                          ('population', 'pool', 'layer', 'ref', 'strata', 'common'))
    assert pop.shape == (8, 4) and pool.shape == (96, 8, 6)
    assert layer.shape == (96, 2, 20, 3) and ref.shape == (96, 8, 12)
    assert mass.shape == (2, 20) and common.shape == (20,)
    np.testing.assert_allclose(pop[0], [262144, 1., 1., 1.], atol=1.e-10)
    for z in [pop, pool, ref]:
        assert np.isfinite(z).all()
        np.testing.assert_allclose(z[..., 2:5, :].sum(-2), z[..., 1, :], rtol=1.e-10, atol=1.e-7)
        np.testing.assert_allclose(z[..., 5:8, :].sum(-2), z[..., 4, :], rtol=1.e-10, atol=1.e-7)
    assert (pop >= 0.).all() and (pool >= 0.).all() and (layer >= 0.).all()
    assert (ref[:, :, :5] >= 0.).all() and (ref[:, :, 7:] >= 0.).all()
    assert (ref[:, :, 10:12] <= ref[:, :, 3:5]+1.e-5).all()
    assert (pool[:, :, 1:3].sum(2) <= pool[:, :, 0]).all()
    np.testing.assert_allclose(layer.sum(2), pool[:, [4, 2], 3:], rtol=1.e-10, atol=1.e-7)
    np.testing.assert_allclose(mass.sum(1), pop[[4, 2], 1])
    overlap = np.prod(mass, axis=0)/np.where(mass.sum(0) > 0., mass.sum(0), 1.)
    np.testing.assert_allclose(overlap/overlap.sum(), common)
    old = np.asarray(base['slot']['pool'])
    for i, k in ((0, 0), (1, -1)):
        np.testing.assert_allclose(pool[:, i].sum(0)[[0, 3, 1, 4]], old[k, :4], rtol=1.e-10)
    z = np.asarray(base['slot']['rows'])
    for i, key in enumerate(['all', 'low']):
        np.testing.assert_allclose(ref[:, i][:, [0, 2, 3, 4, 5, 6]],
                                   z[:, GROUPS.index(key)][:, [0, 1, 4, 5, 6, 7]],
                                   rtol=1.e-10, atol=1.e-7)
    loss = z[:, [GROUPS.index('safety'), GROUPS.index('timeout')]].sum(1)
    lowloss = z[:, GROUPS.index('low')]-z[:, GROUPS.index('low_success')]
    for i, label in enumerate([loss, lowloss]):
        np.testing.assert_allclose(ref[:, i][:, [1, 10, 11]], label[:, [0, 4, 5]], rtol=1.e-9, atol=1.e-5)
    d = np.stack([z[:, GROUPS.index(k), 6:8] for k in AXIS[:-1]]+[ref[:, 4, 5:7]], axis=1)
    n, x = ref[:, 0, 0], ref[:, 0, 5:7]
    return extra, (n, d, x), (ref, layer, common)


def exterior(left, right):
    return left[..., 0]*right[..., 1]-left[..., 1]*right[..., 0]


def direction(n, d, x, freq):
    # Removing only the position diagonal gives the cross-block product.
    m = len(n)
    assert m > 1 and (freq.sum(1) == m).all() and (freq >= 0.).all()
    assert d.shape == (m, d.shape[1], 2) and x.shape == (m, 2)
    denominator = n.sum()**2 - n @ n
    assert denominator > 0.
    total = (freq @ d.reshape(m, -1)).reshape(len(freq), -1, 2)
    joint = exterior(total, (freq @ x)[:, None])
    diagonal = freq @ exterior(d, x[:, None])
    value = (joint-diagonal)/denominator
    center = (1.-1./m)*exterior(d.sum(0), x.sum(0))/denominator
    return value, center


def remainder(ref, layer, common, freq):
    m = len(ref)
    use = common > 0.
    assert use.any()
    z = (freq @ layer[:, :, use].reshape(m, -1)).reshape(len(freq), 2, int(use.sum()), 3)
    total = z[:, :, :, 0:1]
    if (total <= 0).any():
        raise ValueError('empty historical overlap stratum in one or more samples')
    move = z[:, :, :, 1:]/total
    delta = ((move[:, 0]-move[:, 1])*common[use][None, :, None]).sum(1)
    r = freq @ ref[:, 0]
    h = freq @ ref[:, 4]
    projection = h[:, 5:7]/r[:, 0:1]
    cost = (r[:, 7:8]/r[:, 2:3])*(r[:, 8:10]/r[:, 3:5])-1.
    return np.column_stack([delta, projection, cost])


def bands(keys, point, deviations):
    assert deviations.ndim == 2 and np.isfinite(deviations).all()
    se = deviations.std(0, ddof=1)
    assert (se > 0.).all() and len(se) == len(keys)
    critical = np.quantile(np.max(np.abs(deviations/se), axis=1), .95)
    items = {}
    for i, k in enumerate(keys):
        a, err = point[i], se[i]
        items[k] = dict(value=float(a), se=float(err), joint=[float(a-err*critical), float(a+err*critical)])
    return dict(critical=float(critical), items=items)


def inspect(root):
    extra, axis, history = rows(root)
    n, d, x = axis
    size = len(n)
    picks = np.random.default_rng(SEED).integers(0, size, (DRAWS, size))
    freq = np.array([np.bincount(k, minlength=size) for k in picks], dtype=float)
    base = np.ones((1, size))
    point, center = direction(*axis, base)
    sample, _ = direction(*axis, freq)
    denom = n[:, None]*n[None]
    cross = exterior(d[:, None, :, :], x[None, :, None, :])
    off = ~np.eye(size, dtype=bool)
    np.testing.assert_allclose(point[0], cross[off].sum(0)/denom[off].sum(), rtol=1.e-10)
    pos = remainder(*history, base)
    draw = remainder(*history, freq)
    return dict(source=ARCHIVE, seed=SEED, draws=DRAWS, fractions=(d.sum(0)/x.sum(0)).tolist(),
                orientation=bands(AXIS, point[0], sample-center),
                history=bands(MOVES, pos[0], draw-pos))


if __name__ == '__main__':
    print(json.dumps(inspect(Path(sys.argv[1])), allow_nan=False, indent=1))
