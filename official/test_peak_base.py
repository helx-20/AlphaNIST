"""Perturb all visits of each slot at once; recompute every calibrated proposal."""
import numpy as np
from peak_base import MEMBERS, PAIRS, TYPES, panels, simultaneous
from peak_panel import efficiency
from critical_coverage import groupmean


def check():
    rng = np.random.default_rng(1257501)
    # Repeated slots, unequal replication and fixed mass for each of three strata.
    u = np.tile(np.array([1, 2, 2, 4, 4, 4, 5, 5]), 3) + np.repeat(np.arange(3)*8, 8)
    b = u // 8
    n = len(u)
    f = rng.integers(0, 3, n)
    t = rng.integers(1, 351, n)
    c = dict(n=t, y=f, contact=(f == 1), any=(np.arange(n)%2 == 1))
    score = {k:rng.exponential(size=n) for k in MEMBERS}
    avg = {k:np.array([v[u == i].mean() for i in u]) for k, v in score.items()}
    assert all(np.allclose(groupmean(score[k],u), avg[k]) for k in MEMBERS)
    h = {k:dict(proposal=efficiency(b, avg[k], c)) for k in MEMBERS}
    labels, v, d, rows = panels(b, u, c, score, h)
    assert rows == n and d.shape == (12, 48)

    def direct(weight):
        p = weight / np.bincount(b,weight)[b] / 3
        z = {}
        for k in MEMBERS:
            w = avg[k]*weight
            q = .5*(p + w / np.bincount(b,w)[b] / 3)
            for tag in TYPES:
                a = (f != 0) if tag == 'failure' else (f == 1)
                y = a*p/q
                length = q@t
                z[k,tag] = (q@a, q@a/length, length*(q@((y-q@y)**2)))
        r = []
        for a, ref in PAIRS:
            for tag in TYPES:
                x, y = z[a,tag], z[ref,tag]
                r.extend([1.e4*(x[0]-y[0]), 1.e6*(x[1]-y[1]), 100*(x[2]/y[2]-1)])
        return np.asarray(r)

    np.testing.assert_allclose(v, direct(np.ones(n)), atol=1.e-10,rtol=1.e-10)
    for i, slot in enumerate(np.unique(u)):
        e = (u == slot)*.00001
        g = (direct(1+e)-direct(1-e))/.00002
        np.testing.assert_allclose(d[i], g, atol=5.e-7, rtol=1.e-7)
    a = simultaneous(labels, v, d, 52, 100)
    assert a == simultaneous(labels, v, d, 52, 100) and a['critical'] > 1.
    for k, item in a['items'].items():
        assert item['interval'][0] <= item['diff'] <= item['interval'][1]
    flat = {k:score['base'] for k in MEMBERS}
    match = {k:h['base'] for k in MEMBERS}
    _, m, j, _ = panels(b,u,c,flat,match)
    assert np.all(m == 0.) and np.all(j == 0.) and simultaneous(labels,m,j,4)['critical'] == 0.
    bad = u.copy()
    bad[-1] = bad[0]
    try:
        panels(b,bad,c,score,h)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted cross-stratum slot')
    print('checked 12 slots x 48 derivatives, repeated visits, identical rules and inconsistent strata')


if __name__ == '__main__':
    check()
