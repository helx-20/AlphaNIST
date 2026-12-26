"""Group assembly starts using only the earlier table of original lanes."""
import numpy as np

SETS = ('all', 'low', 'warn', 'missing', 'smooth', 'later_alarm', 'covered', 'censored')
CELL = ('weight', 'fail_weight', 'slow_success_weight')
CANDIDATE = ('n', 'fail', 'slow_success') + CELL
CONTROL = ('n', 'fail', 'steps', 'sq_raw', 'sq_scaled', 'proj_raw', 'proj_scaled',
           'new_steps', 'new_raw', 'new_scaled', 'fail_raw', 'fail_scaled')


def classify_clocks(scores, lanes, start, span, cutoff, first=352):
    """Do not attach readings from the next episode. Include checks before the final action."""
    assert lanes.shape == start.shape == span.shape == cutoff.shape
    assert scores.ndim == 2 and len(scores) == 8 and np.isfinite(scores).all()
    assert (lanes >= 0).all() and (lanes < scores.shape[1]).all()
    stop = first+8*len(scores)
    assert ((start >= first) & (start < stop) & (span > 0)).all()
    tick = np.arange(first, stop, 8)[:, None]
    age = tick-start
    live = (age >= 0) & (age < span)
    high = (scores[:, lanes] >= cutoff) & live
    early = (high & (age < 16)).any(0)
    missing = (live & (age < 16)).sum(0) < 2
    later = (high & (age >= 16)).any(0)
    return early, missing, later, start+span > stop


def partition(low, slot, alert, missing, later, truncated):
    assert low.ndim == slot.ndim == 1 and slot.min() >= 0 and slot.max() < len(low)
    n = np.bincount(slot, minlength=len(low))
    assert (n[low] >= 2).all()
    def any_slot(x):
        assert x.dtype == bool and x.shape == slot.shape
        return np.bincount(slot[x], minlength=len(low)) > 0
    warn = low & any_slot(alert)
    miss = low & ~warn & any_slot(missing)
    smooth = low & ~warn & ~miss
    alarm = smooth & any_slot(later)
    censored = smooth & ~alarm & any_slot(truncated)
    covered = smooth & ~alarm & ~censored
    masks = np.stack((np.ones_like(low), low, warn, miss, smooth, alarm, covered, censored))
    np.testing.assert_array_equal(masks[2:5].sum(0), low)
    np.testing.assert_array_equal(masks[5:8].sum(0), smooth)
    return masks, n


def update(q, smooth):
    assert q.ndim == 1 and smooth.dtype == bool and q.shape == smooth.shape
    assert np.isfinite(q).all() and abs(q.sum()-1.) < 1.e-10 and q.min() >= .5/len(q)
    floor = .5/len(q)
    r = (q-floor)*np.where(smooth, .5, 1.)
    new = floor + .5*r/r.sum()
    assert abs(new.sum()-1.) < 1.e-12 and (new >= floor).all()
    assert (new[smooth] <= q[smooth]+1.e-15).all() and (new[~smooth] >= q[~smooth]-1.e-15).all()
    return new


def strata(tasks, count, masks, p):
    assert p.shape == tasks.shape == count.shape and (p > 0).all()
    cells = np.where(masks[1], 4*tasks + np.minimum(count, 5)-2, -1)
    assert ((cells[masks[1]] >= 0) & (cells[masks[1]] < 20)).all()
    pair = np.stack([np.bincount(cells[m], weights=p[m], minlength=20) for m in masks[[4, 2]]])
    overlap = np.zeros(20)
    common = np.minimum(*pair) > 0.
    overlap[common] = 2.*np.prod(pair[:, common], axis=0)/pair[:, common].sum(0)
    assert overlap.sum() > 0
    return cells, pair, overlap/overlap.sum()


def summarize(ref, pool, masks, rule, cells, ratio):
    slot, outcome, steps, weight, _ = pool
    fail = outcome != 0
    slow = (~fail) & (steps > rule.duration[rule.tasks[slot]])
    flags = np.column_stack((np.ones(len(slot)), fail, slow))
    features = np.column_stack((flags, flags*weight[:, None]))
    selected = masks[:, slot]
    candidates = selected.astype('f8') @ features
    by_cell = []
    for m in selected[[4, 2]]:
        assert (cells[slot[m]] >= 0).all()
        item = np.zeros((20, 3))
        np.add.at(item, cells[slot[m]], features[m, 3:])
        by_cell.append(item)
    slot, outcome, steps, w, _, norm, x = ref
    fail = outcome != 0
    u = ratio[slot]
    ss = norm*w[:, None]**2
    control = np.column_stack((np.ones(len(slot)), fail, steps, ss, x, u*steps, ss/u[:, None],
                               fail[:, None]*ss))
    assert control.shape == (len(slot), len(CONTROL))
    return candidates, np.stack(by_cell), masks[:, slot].astype('f8') @ control
