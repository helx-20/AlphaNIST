"""Paired counts in a fixed number of trials, clustered by bank and start."""
import numpy as np

ARMS = ('a', 'b', 'c', 'd', 'e')
FLAGS = ('end', 'any', 'adjacent')
DELTA = {'da': {'d': 1, 'a': -1}, 'ed': {'e': 1, 'd': -1},
         'ba': {'b': 1, 'a': -1}, 'ca': {'c': 1, 'a': -1},
         'interaction': {'d': 1, 'b': -1, 'c': -1, 'a': 1}}


def classify(x):
    assert x.ndim == 2 and x.shape[1] == 32
    assert np.isfinite(x).all() and (x >= 0).all()
    b = x > 50.
    return np.column_stack([b[:, -1], b.any(1), (b[:, :-1] & b[:, 1:]).any(1)])


def paired(z, unit, group, seed=120703, count=10000):
    # Derivative of a stratum total projected onto the recorded number of trials.
    assert unit.shape == group.shape == (len(z),)
    assert np.isfinite(z).all()
    _, u = np.unique(unit, return_inverse=True)
    n = int(u.max()) + 1
    g = np.empty(n, dtype=int)
    g[u] = group
    assert np.array_equal(g[u], group)
    v = np.zeros((n, z.shape[1]))
    for h in np.unique(group):
        hit = (group == h)
        assert (g == h).sum() > 1
        np.add.at(v, u[hit], z[hit] - z[hit].mean(0))
        assert np.abs(v[g == h].sum(0)).max() < 1.e-8
    mean, se = z.sum(0), np.linalg.norm(v, axis=0)
    ok = se > 1.e-10
    rng = np.random.default_rng(seed)
    maxima = []
    if ok.any():
        w = v[:, ok] / se[ok]
        for j in range(0, count, 96):
            mult = rng.integers(2, size=(min(count-j, 96), n), dtype=np.int8)*2-1
            maxima.extend(np.abs(mult @ w).max(1))
    crit = np.quantile(maxima, .95, method='higher') if maxima else 0.
    return dict(units=n, count=count, seed=seed, critical=crit, variable=int(ok.sum())), [
        dict(diff=x, se=s, interval=[x-crit*s, x+crit*s] if flag else None)
        for x, s, flag in zip(mean, se, ok, strict=True)]


def compare(x, y):
    assert x.dtype == y.dtype == bool and x.shape == y.shape and x.shape[1] == 3
    both = (x & y).sum(0)
    add = (~x & y).sum(0)
    remove = (x & ~y).sum(0)
    assert np.array_equal(x.sum(0)+add-remove, y.sum(0))
    return dict(both=both.tolist(), new=add.tolist(), lost=remove.tolist(),
                flips=(add+remove).tolist())


def stats(rows, unit, group, count=10000):
    assert set(rows) == {k+r for k in ARMS for r in '12'}
    n = len(unit)
    assert all(v.dtype == bool and v.shape == (n,3) for v in rows.values())
    assert all(not ((v[:,0] | v[:,2]) & ~v[:,1]).any() for v in rows.values())
    overall = {}
    sites = {}
    mean = {}
    for k in ARMS:
        x,y = (rows[k+r] for r in '12')
        m = (x.astype(float) + y.astype(float)) / 2.
        mean[k] = m
        overall[k] = dict(first=x.sum(0).tolist(), second=y.sum(0).tolist(), average=m.sum(0).tolist(),
                          repeats=compare(x,y), first_a=compare(rows['a1'],x),
                          second_a=compare(rows['a2'],y), first_d=compare(rows['d1'],x),
                          second_d=compare(rows['d2'],y))
        sites[k] = [m[group % 5 == t].sum(0).tolist() for t in range(5)]
        assert np.array_equal(np.sum(sites[k], axis=0), m.sum(0))
    z = np.column_stack([sum(q*mean[a] for a,q in v.items()) for v in DELTA.values()])
    assert z.shape == (n, 15)
    test, records = paired(z, unit, group, count=count)
    labels = [k+'_'+m for k in DELTA for m in FLAGS]
    return dict(n=n, flags=list(FLAGS), comparison=overall, tasks=sites, **test,
                intervals=dict(zip(labels, records, strict=True)))
