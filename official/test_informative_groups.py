"""Algebra and edge cases for the training-only screen."""
import numpy as np
from informative_groups import project, first_pair, quantile90, categories, Rule, matrix, GROUPS, COLUMNS, fit


def projection():
    rng = np.random.default_rng(8467)
    n, d = 167, 253
    y = rng.normal(size=(n, d))
    t = rng.integers(1, 351, size=n)
    a, b = rng.normal(size=(2, d))/130.
    w = rng.uniform(.1, 2., n).astype('f4').astype('f8')
    inv = np.stack([np.ones(d), np.exp(rng.normal(size=d))*1000.])
    size = np.linalg.norm((a+b)*inv, axis=1)
    inner = (inv**2)@(a*b)
    norm = y**2@(inv**2).T
    cost = ((y-t[:, None]*a)*(y-t[:, None]*b))@(inv**2).T*w[:, None]**2
    x = project(norm, cost, t, w, inner, size)
    direct = (w[:, None]*y) @ (((a+b)*inv**2)/size[:, None]).T
    np.testing.assert_allclose(x, direct, atol=2.e-8, rtol=2.e-10)
    assert np.max(np.abs(x.sum(0)-direct.sum(0))) < 1.e-7


def clocks():
    record = np.arange(8*3).reshape(8, 3)/24.
    for birth in range(352, 416):
        for length in [1, 7, 8, 9, 15, 16, 17, 350]:
            for lane in range(3):
                ok = [v[lane] for t, v in zip(range(352, 416, 8), record)
                      if birth <= t < birth+length]
                want = max(ok[:2]) if len(ok) >= 2 else -1.
                got = first_pair(record, np.array([birth]), np.array([lane]), np.array([length]))
                assert got[0] == want


def masks():
    assert quantile90(np.arange(10), np.ones(10)) == 8
    assert quantile90(np.array([3, 1, 3]), np.array([.1, 3., .1])) == 1
    count = np.array([0, 1, 1, 2, 2, 2])
    bad = np.array([0, 0, 1, 1, 0, 0])
    risk = np.array([1., 1., .1, .7, .5, .4])
    h = categories(count, bad, risk, np.full(6, .5))
    np.testing.assert_array_equal(h, np.arange(6))
    rule = Rule(np.zeros(6, int), h, np.array([.5]), np.array([20]), np.array([.1]))
    low = np.full(6, 5)
    code = np.array([0, 0, 0, 0, 1, 2])
    steps = np.array([20, 20, 21, 25, 19, 350])
    peak = np.array([.05, .1, 0., -1., .05, .05])
    hits = rule.labels(low, code, steps, peak)
    for g, pos in {'ordinary': [0], 'warning': [1, 2], 'missing': [3], 'low_success': [0, 1, 2, 3]}.items():
        np.testing.assert_array_equal(np.flatnonzero(hits[g]), pos)
    val = matrix(hits, steps, np.ones(6), np.ones((6, 2)), np.zeros((6, 2)))
    assert val.shape == (len(GROUPS), len(COLUMNS)) and val[0, 0] == 6
    tasks = np.tile(np.arange(5), 10)
    slot = np.repeat(np.arange(50), 2)
    fitted = fit(tasks, np.arange(50), slot, np.zeros(100), 1+slot, np.ones(100), slot/100.)
    np.testing.assert_array_equal(fitted.initial, np.arange(40, 45))
    assert (fitted.history == 5).sum() == 40 and (fitted.history == 4).sum() == 10


if __name__ == '__main__':
    projection()
    clocks()
    masks()
    print('Projection, 1536 timing cases, ties, history and nonoverlap verified')
