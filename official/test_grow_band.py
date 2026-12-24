"""Boundary and common-resample tests for the complete 16-contrast family."""
import numpy as np

from grow_band import assess, design


def test():
    rng = np.random.default_rng(491)
    slots = np.broadcast_to(np.array([0, 1, 1, 2, 3, 3, 4, 4, 4, 4]), (5, 5, 10)).copy()
    assert len(design(60)) == 4 and len(design(64)) == 13
    terms = design(65)
    assert len(terms) == 16 and terms['level65'][-1] == 1
    np.testing.assert_allclose(terms['open_mean'], [0, 0] + [1/6] * 6 + [0])
    np.testing.assert_array_equal(terms['closed_change'], [0, -1] + [0] * 6 + [1])
    np.testing.assert_array_equal(terms['change65'], [-1] + [0] * 7 + [1])
    y = rng.integers(0, 3, (9, 2, *slots.shape), dtype=np.int8)
    y[2] = y[0]
    y[8] = y[1]
    z = assess(y, slots, 65, 100)
    assert z['size'] == 16 and z['radius'] > 0
    for tag in ('change59', 'closed_change'):
        assert z['comparisons'][tag]['individual'] == [0, 0]
    dy = (y[:, 1] == 0).sum((1, 2, 3)) - (y[:, 0] == 0).sum((1, 2, 3))
    q = assess(y[:, ::-1], slots, 65, 100)
    for name, v in terms.items():
        r = z['comparisons'][name]
        np.testing.assert_allclose(r['net'], dy @ v)
        np.testing.assert_allclose(r['net'] + r['timeout'] + r['safety'], 0, atol=1.e-10)
        np.testing.assert_allclose(r['joint'], -np.array(q['comparisons'][name]['joint'])[::-1])
        assert abs(r['joint'][1] - r['pp'] - z['radius']) < 1.e-9
    y[:, 1] = y[:, 0]
    assert assess(y, slots, 65, 100)['radius'] == 0
    y[3, 1, 0, 1, 0] = 3
    try:
        assess(y, slots, 65, 100)
    except AssertionError:
        pass
    else:
        raise AssertionError('unknown outcome accepted')


if __name__ == '__main__':
    test()
    print('GROW_BAND_PASS')
