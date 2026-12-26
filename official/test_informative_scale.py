"""Check the matched-mean diagnostic against all ordered pairs and small bootstraps."""
import itertools
import numpy as np
from informative_scale import compare, calibrate
from informative_groups import GROUPS, COLUMNS
from informative_stats import ordered, features


def run():
    z = np.zeros((3, len(GROUPS), len(COLUMNS)))
    z[:, 0, 0] = [23, 7, 9]
    z[:, 0, 6:8] = [[20, -3], [5, 2], [-2, 9]]
    z[:, GROUPS.index('ordinary'), 6:8] = [[1, -2], [1, 4], [-2, 1]]
    z[:, GROUPS.index('low'), 6:8] = [[5, -6], [4, 7], [2, 5]]
    c = calibrate(z)
    d, x = features(z)[-2:]
    np.testing.assert_allclose((x-d).mean(0), c*x.mean(0))
    assert not np.allclose((x-d).T @ z[:, 0, 0], c*(x.T @ z[:, 0, 0]))
    d = d+np.array([.3, -.1, .5, .4])
    n = len(d)
    point, shift = compare(x, d, c, np.ones((1, n)))
    picks = list(itertools.product(range(n), repeat=n))
    resample = np.array([np.bincount(i, minlength=n) for i in picks], dtype=float)
    bs, _ = compare(x, d, c, resample)
    np.testing.assert_allclose(bs.mean(0), (point+shift)[0], atol=1.e-12)
    for values, indices in zip(bs, picks, strict=True):
        a, b = x[list(indices)], d[list(indices)]
        u, v = a-b, c*a
        np.testing.assert_allclose(values[0], (u-v).mean(0), atol=1.e-12)
        np.testing.assert_allclose(values[1], u.var(0, ddof=1)-v.var(0, ddof=1), atol=1.e-12)
        bp = [(u[i]-a[i])*(u[j]-a[j])-(v[i]-a[i])*(v[j]-a[j])
              for i, j in itertools.permutations(range(n), 2)]
        np.testing.assert_allclose(values[2], np.mean(bp, axis=0), atol=1.e-12)
        np.testing.assert_allclose(values[3], ordered(b, a)-ordered((1.-c)*a, a), atol=1.e-12)
    same, _ = compare(x, (1.-c)*x, c, resample)
    np.testing.assert_allclose(same, 0., atol=1.e-12)
    try:
        calibrate(z*0. + (np.arange(len(COLUMNS)) == 0))
        raise AssertionError('zero mean accepted')
    except ValueError:
        pass


if __name__ == '__main__':
    run()
    print('matched projection, deletion, independent pairs and all 27 bootstraps ok')
