"""Exhaustive cross-block centering, denominators, empty strata and source weights."""
import itertools
import numpy as np
from history_stats import exterior, direction, remainder


def tests():
    n = np.array([275., 842., 466., 110.])
    x = np.array([[3., -1.], [4., .2], [-2., 5.], [1., 3.]])
    z = np.array([[1., 2.], [3., 4.], [2., -2.], [-1., 0.]])
    d = np.stack([x, -x, .25*x, x[:, ::-1], z], axis=1)
    picks = list(itertools.product(range(4), repeat=4))
    freq = np.array([np.bincount(t, minlength=4) for t in picks])
    values, center = direction(n, d, x, freq)
    np.testing.assert_allclose(values.mean(0), center, atol=1.e-15)
    np.testing.assert_allclose(values[:, :3], 0., atol=1.e-15)
    div = sum(n[i]*n[j] for i in range(4) for j in range(4) if i != j)
    for value, ids in zip(values, picks, strict=True):
        check = sum(exterior(d[a], x[b]) for i, a in enumerate(ids)
                    for j, b in enumerate(ids) if i != j)/div
        np.testing.assert_allclose(value, check, atol=1.e-15)
    # A positive scalar projection in both channels does not imply proportionality.
    k = np.array([1., 2.])
    new = x[:, None, :]*k
    est, _ = direction(n, new, x, np.ones((1, 4)))
    assert est[0, 0] < 0
    same, _ = direction(n, new[..., ::-1], x[:, ::-1], np.ones((1, 4)))
    np.testing.assert_allclose(est, -same)
    rng = np.random.default_rng(843)
    ref = rng.uniform(.2, 2., size=(4, 8, 12))
    ref[:, 0, 7:10] = ref[:, 0, 2:5]
    layer = rng.uniform(0., 1., size=(4, 2, 3, 3))
    layer[:, :, 2] = 0.
    common = np.array([.2, .8, 0.])
    result = remainder(ref, layer, common, freq)
    for res, ids in zip(result, picks, strict=True):
        v = layer[list(ids)].sum(0)
        diff = sum(common[t]*(v[0, t, 1:]/v[0, t, 0]-v[1, t, 1:]/v[1, t, 0]) for t in [0, 1])
        proj = ref[list(ids), 4, 5:7].sum(0)/ref[list(ids), 0, 0].sum()
        np.testing.assert_allclose(res, np.r_[diff, proj, 0., 0.], atol=1.e-13)
    try:
        remainder(ref, layer, np.array([.2, .7, .1]), freq)
        raise AssertionError('empty cells used')
    except ValueError:
        pass


if __name__ == '__main__':
    tests()
    print('256 grouped bootstraps, scaled and reversed axes, future strata and empty cells ok')
