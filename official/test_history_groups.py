"""Synthetic episodes at every clock edge, competing historical labels and a proposal check."""
import numpy as np
from history_groups import classify_clocks, partition, update, strata, summarize
from informative_groups import Rule, first_pair


def test_timing():
    start = np.repeat(np.arange(352, 416), 41)
    span = np.tile(np.arange(1, 42), 64)
    cut = np.full(len(start), .5)
    lane = np.arange(len(start))
    score = np.random.default_rng(8426).integers(0, 3, (8, len(start)))/2.
    flags = classify_clocks(score, lane, start, span, cut)
    direct = []
    for b, n, l in zip(start, span, lane, strict=True):
        a = [score[i, l] >= .5 for i, t in enumerate(range(352, 416, 8)) if b <= t < b+n]
        direct.append((any(a[:2]), len(a) < 2, any(a[2:]), b+n > 416))
    np.testing.assert_array_equal(np.stack(flags).T, direct)
    peak = first_pair(score, start, lane, span)
    np.testing.assert_array_equal(flags[1], peak < 0.)
    np.testing.assert_array_equal(flags[0] & ~flags[1], peak >= cut)


def run():
    test_timing()
    low = np.r_[np.ones(6, dtype=bool), False]
    slot = np.repeat(np.arange(7), [2, 2, 2, 2, 2, 3, 1])
    hit = lambda *ids: np.isin(np.arange(len(slot)), ids)
    masks, count = partition(low, slot, hit(1, 8, 13), hit(1, 3), hit(4), hit(4, 6))
    np.testing.assert_array_equal(masks[2], [1, 0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(masks[3], [0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(masks[4], [0, 0, 1, 1, 0, 1, 0])
    np.testing.assert_array_equal(np.where(masks[5:])[1], [2, 5, 3])
    tasks = np.array([0, 0, 0, 1, 1, 0, 1])
    p = np.ones(7)/7.
    cells, mass, common = strata(tasks, count, masks, p)
    np.testing.assert_array_equal(cells, [0, 0, 0, 4, 4, 1, -1])
    np.testing.assert_allclose(mass.sum(1), [3/7., 2/7.])
    np.testing.assert_allclose(common[[0, 4]], [.5, .5])
    q = p + np.arange(-3, 4)/50.
    new = update(q, masks[4])
    for m in [np.ones(7, bool), np.zeros(7, bool)]:
        np.testing.assert_allclose(update(q, m), q)
    u = new/q
    b = np.arange(7)**2
    np.testing.assert_allclose(q @ (b/u), new @ (b/u**2))
    np.testing.assert_allclose(new @ (p/new*b), p @ b)
    full = Rule(tasks, np.zeros(7, int), np.zeros(5), np.array([2, 4]), np.ones(2))
    args = (np.arange(7), np.array([0, 1, 0, 0, 2, 1, 0]),
            np.arange(1, 8), p/q, -np.ones(7))
    ref = (*args, np.column_stack([b, b+1]), np.column_stack([b-1., -b]))
    pool, layer, refstats = summarize(ref, args, masks, full, cells, u)
    np.testing.assert_allclose(pool[4, :3], [3, 1, 1])
    np.testing.assert_allclose(layer.sum(1), pool[[4, 2], 3:])
    np.testing.assert_allclose(refstats[0, 7], u @ args[2])
    np.testing.assert_allclose(refstats[0, 8], (b*(p/q)**2/u).sum())
    np.testing.assert_allclose(refstats[0, 10], np.sum((b*(p/q)**2)[[1, 4, 5]]))


if __name__ == '__main__':
    run()
    print('2624 clock lifetimes, group priority, target weighting, coverage and costs verified')
