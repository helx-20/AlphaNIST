"""Only synthetic equal-policy inputs. Reject mixups of the two 59k checkpoints."""
from copy import deepcopy

import numpy as np

from grow_band_note import render, validate
from grow_band import assess
from fixed_five import STAMP, TASKS


def test():
    slots = np.zeros((5, 5, 2), dtype=np.int64)
    rows = np.zeros((9, 2, *slots.shape), dtype=np.int8)
    p = assess(rows, slots, 65, 100)
    p['reps'] = 5000
    order = [[m + str(i) for m in ('flowplain','flowtree')] for i in (58, 59)]
    order.extend([[m + str(i) for m in ('growplain','growtree')] for i in range(59, 66)])
    counts = {k:dict(clean=102400, safety=0, timeout=0) for row in order for k in row}
    d = dict(end=65000, complete=True, tasks=list(TASKS), manifest=STAMP, slots=37530, trials=102400,
             order=order, counts=counts,
             sources={k:'' for k in ['global58both.json', 'global59both.json'] + [f'grow{i}.json' for i in range(59, 66)]}, **p)
    text = render(d)
    assert '两个关熵终点' in text and '都包含零' in text and '前六点平均' in text
    for case in range(5):
        alt = deepcopy(d)
        if case == 0:
            alt['order'][1], alt['order'][2] = alt['order'][2], alt['order'][1]
        if case == 1:
            alt['counts']['growplain60'].update(clean=102399, safety=1)
        if case == 2:
            alt['comparisons']['level65']['joint'][0] = -1
        if case == 3:
            alt['comparisons']['open_mean']['coefficients'][8] = 0.2
        if case == 4:
            del alt['sources']['grow59.json']
        try:
            validate(alt)
        except AssertionError:
            continue
        raise AssertionError(case)


if __name__ == '__main__':
    test()
    print('GROW_BAND_NOTE_PASS')
