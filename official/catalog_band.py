"""Joint five-time follow-up to the already locked selection. No feedback to training."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_progress import AGES, timeline
from fixed_five import STAMP
from global_average import load_panel
from replica_choice import CONTROL, ORDER
from replica_metric import check_slots
from score_bands import sample
from state_risk import digest


def band(draws, point):
    assert draws.shape[1:] == point.shape and point.size and draws.shape[0] > 0
    deviation = abs(draws - point).reshape(len(draws), -1).max(axis=1)
    radius = float(np.percentile(deviation, 95))
    return dict(size=point.size, radius=radius)


def row(net, safety, timeout, draws, n, radius):
    center = 100 * float(net) / n
    assert abs(net + safety + timeout) < 1.e-8
    return dict(net=float(net), safety=float(safety), timeout=float(timeout), pp=center,
                individual=np.percentile(draws, [2.5, 97.5]).tolist(),
                joint=[center - radius, center + radius])


def assess(y, slots, reps=5000):
    assert y.shape == (5, len(ORDER) + 1, *slots.shape) and np.isin(y, [0, 1, 2]).all()
    assert slots.ndim == 3 and slots.shape[:2] == (5, 5)
    assert reps >= 100 and reps % 100 == 0
    # Same draw, same control, same initial slots and all five checkpoints retained together.
    delta = []
    for i in (0, 1, 2):
        v = (y == i).astype(np.int8)
        delta.append(v[:, 1:] - v[:, :1])
    assert not np.any(sum(delta))
    totals = np.stack([d.sum((2, 3, 4)) for d in delta])
    net = totals[0]
    z = delta[0].reshape(-1, *slots.shape).transpose(1, 2, 3, 0)
    boots = (100 * sample(z, slots, reps)).reshape(reps, *net.shape)
    means = boots.mean(axis=1)
    point = net * (100 / slots.size)
    pair_index = list(combinations(range(len(ORDER)), 2))
    def gaps(a):
        return np.stack([a[..., i] - a[..., j] for i, j in pair_index], axis=-1)
    draws = gaps(means)
    bands = dict(levels=band(boots, point), averages=band(means, point.mean(0)),
                 between=band(draws, gaps(point.mean(0))))
    summary = {}
    for i, m in enumerate(ORDER):
        levels = [row(*totals[:, j, i], boots[:, j, i], slots.size, bands['levels']['radius'])
                  for j in range(5)]
        avg = row(*totals[:, :, i].mean(1), means[:, i], slots.size, bands['averages']['radius'])
        summary[m] = dict(levels=levels, average=avg,
                          tasks=delta[0][:, i].sum((1, 3)).mean(0).tolist(),
                          banks=delta[0][:, i].sum((2, 3)).mean(0).tolist(),
                          last_three=np.percentile(boots[:, 2:, i].mean(1), [2.5, 97.5]).tolist())
        for a in ('tasks', 'banks'):
            assert abs(sum(summary[m][a]) - avg['net']) < 1.e-8
    comparisons = {}
    for k, (i, j) in enumerate(pair_index):
        a = (totals[:, :, i] - totals[:, :, j]).mean(1)
        key = ORDER[i] + '_minus_' + ORDER[j]
        comparisons[key] = row(*a, draws[:, k], slots.size, bands['between']['radius'])
    return dict(bands=bands, rows=summary, pairs=comparisons, reps=reps)


def run(root):
    p, selected = timeline(Path.cwd())
    observations, slots, sources, reports = zip(*(load_panel(root, k * 1000, 'catalog') for k in AGES), strict=True)
    for k, ix, report in zip(AGES, slots, reports, strict=True):
        check_slots(ix)
        assert report == p[k] and np.array_equal(ix, slots[0])
    avg = Path('catalogAverage63.json')
    prior = json.loads(avg.read_bytes())
    assert prior['manifest'] == STAMP and prior['sources'] == list(sources[2:])
    y = np.stack([np.stack([v[m][0] for m in (CONTROL, *ORDER)]) for v in observations])
    result = assess(y, slots[0])
    for m, r in result['rows'].items():
        key = m + '_minus_' + CONTROL
        for k, v in zip(AGES, r['levels'], strict=True):
            previous = p[k]['pairs'][key]['outcomes']
            for field, stat in [('net', 'clean'), ('safety', 'safety'), ('timeout', 'timeout')]:
                assert v[field] == previous[stat]['net']
            np.testing.assert_allclose(v['individual'], previous['clean']['macro']['interval'], atol=1.e-10, rtol=0)
        before = prior['pairs'][key]['clean']['mean']['macro']['interval']
        np.testing.assert_allclose(r['last_three'], before, atol=1.e-10, rtol=0)
    return dict(ages=list(AGES), sources=list(sources), prior=digest(avg),
                locked=digest(Path('replicaChoice63.json')), selected=selected,
                manifest=STAMP, control=CONTROL, trials=102400, slots=37530, **result)


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
