"""Post-hoc checks using selected independent continuations and late clocks, with no resimulation."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from informative_source import setup, card, fit, source, load, PATH, TABLE, FIRST, CLOCK, FULL, STOP, GROUPS
from informative_groups import first_pair
from informative_stats import PIN, read

PAIRS = ('all', 'tracked', 'low_before', 'others_before', 'ordinary_a', 'other_clean_a')
FIELDS = ('n', 'both_ok', 'fail_a_only', 'fail_c_only', 'both_fail', 'weight', 'either_only_weight',
          'clean_a_weight', 'fail_c_if_clean_weight', 'different_time', 'sum_absolute_time_gap',
          'sum_absolute_discount_gap', 'safety_c_only', 'timeout_c_only')
TRACK = ('later_high', 'observed_low', 'right_censored')
REFCOL = ('n', 'steps', 'weight', 'sq_raw', 'sq_scaled', 'proj_raw', 'proj_scaled')


def at_birth(birth, ticks, lane, steps, limit):
    """Partition eligible trajectories by any later alarm, complete coverage, or censoring."""
    assert birth.shape == lane.shape == steps.shape == limit.shape
    t = np.array(CLOCK)[:, None]
    third = ((birth+7)//8)*8+16
    active = (t >= third) & (t < birth+steps)
    later = ((ticks[:, lane] >= limit) & active).any(0)
    complete = birth+steps <= STOP
    return np.where(later, 0, np.where(complete, 1, 2))


def assigned(t0, split, duration, slot, risk, outcome, rule):
    """Use an anchor from within the recorded population. 'before' never sees A's ending."""
    t1 = 8*((t0+7)//8)+8
    tracked = (t0 >= FIRST) & (t1 <= split)
    assert ((risk >= 0.) == tracked).all()
    low = tracked & (rule.history[slot] == 5) & (risk < rule.early[rule.tasks[slot]])
    win = outcome[:, 0] == 0
    ordinary = low & win & (duration <= rule.duration[rule.tasks[slot]])
    return np.stack([np.ones_like(win), tracked, low, tracked & ~low, ordinary, tracked & win & ~ordinary])


def summarize(start, duration, outcome, weight, masks):
    # Do not use A-B as an independent continuation. Every original is counted once.
    fa = outcome[:, 0] != 0
    fc = outcome[:, 2] != 0
    ok = ~fa & ~fc
    assert (duration > 0).all() and (duration+start[:, None] <= 350).all()
    gap = np.abs(duration[:, 0]-duration[:, 2])
    term = .995**(duration+start[:, None]-1)
    measured = np.column_stack((
        np.ones(len(fa)), ok, fa & ~fc, ~fa & fc, fa & fc, weight, weight*(fa != fc),
        weight*(~fa), weight*(~fa & fc), ok & (gap > 0), gap*ok,
        np.abs(term[:, 0]-term[:, 2])*ok, ~fa & (outcome[:, 2] == 1), ~fa & (outcome[:, 2] == 2)))
    assert measured.shape == (len(fa), len(FIELDS))
    return masks.astype('f8') @ measured


def inspect_pairs(z, ac, rule):
    slot, a, c, w = ac
    cells = [p for p in z['panels'] if p['t'] >= FIRST]
    t = np.concatenate([np.full(len(p['ages'])//2, p['t'], int) for p in cells])
    age = np.concatenate([p['ages'][::2].numpy() for p in cells])
    lane = z['coupling']['lanes'].numpy()[:, 0]
    times = z['steps'].numpy()
    outcome = z['coupling']['outcomes'].numpy()
    np.testing.assert_array_equal(outcome[:, 0], a)
    np.testing.assert_array_equal(outcome[:, 2], c)
    born = t-age
    field = np.stack([p['risk81'].numpy()[:, 2] for p in cells])
    peak = np.full(len(t), -1.)
    # Last usable observation is the pre-action state at the split, inclusive.
    mark = born >= FIRST
    peak[mark] = first_pair(field, born[mark], lane[mark], age[mark]+1)
    duration = times[:, 0]+age
    masks = assigned(born, t, duration, slot, peak, outcome, rule)
    return summarize(age, times, outcome, w, masks)


def late(z, obs, rule):
    slot, code, t, w, peak, norm, x = obs
    mask = rule.labels(slot, code, t, peak)['ordinary']
    b, l = (z['reference'][k].numpy()[mask] for k in ('birth', 'lane'))
    ticks = np.stack([p['risk81'].numpy()[:, 2] for p in z['panels'] if p['t'] >= FIRST])
    tiers = at_birth(b, ticks, l, t[mask], rule.early[rule.tasks[slot[mask]]])
    m = np.column_stack((np.ones(len(w)), t, w, w[:, None]**2*norm, x))[mask]
    return np.stack([m[tiers == j].sum(0) for j in range(3)])


def run(jobs, root, work):
    base = read(work/'infoSums84.json', PIN)
    context, seen = setup(jobs, root, work)
    archives = []
    for law, v in [('ten', 41), ('slot', 42)]:
        rows = []
        q = np.load(work/f'fixed72-{law}.npy', allow_pickle=False)
        assert hashlib.sha256(q.astype('<f8').tobytes()).hexdigest() == TABLE[law]
        records = source(work, law)[0]
        for rec in records:
            assert rec['initial'] not in seen
            seen.add(rec['initial'])
            filename = 'fit-{}-{}.pt'.format(rec['index'], rec['rank'])
            z = load(jobs/f'FzJudgeFirstfz{v}'/PATH/filename, rec['file'])
            ref, pool, ac, _ = card(z, context, q)
            if law == 'ten':
                archives.append(pool)
            else:
                rows.append((inspect_pairs(z, ac, rule), late(z, ref, rule)))
            del z
        if law == 'ten':
            rule = fit(*context[:2], *(np.concatenate(a) for a in zip(*archives, strict=True)))
            assert hashlib.sha256(rule.history.astype('<i8').tobytes()).hexdigest() == base['cuts']['signature']
            for k in ('duration', 'initial', 'early'):
                np.testing.assert_array_equal(getattr(rule, k), base['cuts'][k])
            del archives
    assert len(rows) == 192 and len(seen) == base['starts']
    pairs, late_rows = [np.stack(v).reshape(96, 2, *v[0].shape).sum(1) for v in zip(*rows, strict=True)]
    result = dict(parent=PIN, pairs=PAIRS, fields=FIELDS, track=TRACK, columns=REFCOL,
                  ac=pairs.tolist(), later=late_rows.tolist())
    verify(result, base)
    return result


def verify(data, base):
    assert data['parent'] == PIN and tuple(data['pairs']) == PAIRS and tuple(data['fields']) == FIELDS
    assert tuple(data['track']) == TRACK and tuple(data['columns']) == REFCOL
    ac, later = np.array(data['ac']), np.array(data['later'])
    assert ac.shape == (96, 6, len(FIELDS)) and later.shape == (96, 3, len(REFCOL))
    assert (ac >= 0).all() and np.isfinite(ac).all() and np.isfinite(later).all()
    np.testing.assert_array_equal(ac[:, :, 1:5].sum(2), ac[:, :, 0])
    np.testing.assert_array_equal(ac[:, :, 12:14].sum(2), ac[:, :, 3])
    np.testing.assert_allclose(ac[:, 2:4].sum(1), ac[:, 1], atol=1.e-9)
    assert (ac[:, 4, 0] <= ac[:, 2, 0]).all() and (ac[:, :, 9] <= ac[:, :, 1]).all()
    np.testing.assert_array_equal(ac[:, 4:6, 0].sum(1), ac[:, 1, 1]+ac[:, 1, 3])
    np.testing.assert_allclose(ac[:, 0].sum(0)[[0, 5, 1, 2, 3, 4, 6, 7, 8]], base['slot']['ac'][0])
    obs = np.array(base['slot']['rows'])[:, GROUPS.index('ordinary'), :]
    np.testing.assert_allclose(later.sum(1), obs[:, [0, 1, 2, 4, 5, 6, 7]], rtol=2.e-10, atol=1.e-7)


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path, sys.argv[1:])), allow_nan=False, separators=(',', ':')))
