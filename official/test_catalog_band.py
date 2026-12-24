"""Shared repeated initial slots should cancel shared errors exactly."""
import numpy as np

from catalog_band import assess, ORDER


def test():
    slots = np.tile([0, 0, 1, 2, 1, 3], (5, 5, 1))
    y = np.random.default_rng(817).integers(0, 3, (5, 8, *slots.shape), dtype=np.int8)
    y[:, 2] = y[:, 1]
    y[:, 3] = y[:, 0]
    z = assess(y, slots, 200)
    assert [z['bands'][k]['size'] for k in ('levels', 'averages', 'between')] == [35, 7, 21]
    assert z['pairs'][ORDER[0] + '_minus_' + ORDER[1]]['individual'] == [0, 0]
    assert z['rows'][ORDER[2]]['average']['individual'] == [0, 0]
    rev = assess(y[::-1], slots, 200)
    for m, v in z['rows'].items():
        mean, other = v['average'], rev['rows'][m]['average']
        assert abs(mean['net'] - sum(r['net'] for r in v['levels']) / 5) < 1.e-10
        np.testing.assert_allclose(mean['joint'], other['joint'], atol=1.e-10, rtol=0)
        np.testing.assert_allclose(mean['individual'], other['individual'], atol=1.e-10, rtol=0)
    y[1, 2, 2, 1, 0] = -1
    try:
        assess(y, slots, 200)
    except AssertionError:
        return
    raise AssertionError('invalid lane outcome')


if __name__ == '__main__':
    test()
    print('CATALOG_BAND_PASS')
