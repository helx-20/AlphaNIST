"""Compare the weighted computation with explicit ordered pairs, including tied draws."""
import itertools
import numpy as np
from informative_groups import GROUPS, COLUMNS, NAMES
from informative_stats import estimates, features, ordered, review, ITEMS


def verify():
    rng = np.random.default_rng(61120)
    raw = rng.normal(size=(4, len(GROUPS), len(COLUMNS)))
    raw[:, 0, 0] = [3, 9, 2, 1]
    f = features(raw)
    boot = np.asarray(list(itertools.product(range(4), repeat=4)))
    weight = np.array([np.bincount(i, minlength=4) for i in boot])
    est, _ = estimates(f, weight)
    for pos, i in enumerate(boot):
        np.testing.assert_allclose(est[pos, -4:], ordered(f[2][i], f[3][i]), rtol=1.e-12, atol=1.e-12)
        expected = raw[i][:, [GROUPS.index(n) for n in NAMES], 6:8].sum(0).flatten()/raw[i, 0, 0].sum()
        np.testing.assert_allclose(est[pos, :-4], expected)
    point, offset = estimates(f, np.ones((1, 4)))
    np.testing.assert_allclose(est[:, -4:].mean(0), point[0, -4:]+offset[0], atol=1.e-12)
    assert len(ITEMS) == 14 and len(set(ITEMS)) == 14
    test = review(raw)
    assert list(test['items']) == list(ITEMS)
    print('256 ordered bootstrap draws, fixed random denominators, centering and joint checks passed')


if __name__ == '__main__':
    verify()
