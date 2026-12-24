"""Exercise both ends of the plotting window with synthetic inputs only."""
from pathlib import Path
import sys

from flat_curve import draw, prepare, COLUMNS


def test(target=None):
    data = {54: {m: {'clean': 100823} for m in COLUMNS}}
    for age in range(55, 66):
        counts = {m: 100820 + 32 * k + 3 * age + (650 if age == 65 else 0)
                  for k, m in enumerate(COLUMNS)}
        counts['plain'] += [0, -80, -274, 61, -160, 118, -200, 37, -12, 55, 142, 65][age - 54]
        counts['tree'] -= [0, 151, -73, 201, 511, 34, 335, 221, 144, 322, 260, 188][age - 54]
        data[age] = {m: {'clean': v} for m, v in counts.items()}
    early = {m: {'clean': 101410 + 73 * k} for k, m in enumerate(COLUMNS)}
    for last in (59, 65):
        part = {k: v for k, v in data.items() if k <= last}
        x, series = prepare(part, early)
        assert len(x) == last - 53 and series['tree'][1] == 101556
        assert int(series['tree'][0][4] - series['uniform'][0][4]) == -447
    if target:
        draw(data, early, target, True)
    for bad in ({k: v for k, v in data.items() if k != 60},
                {**data, 54: {m: {'clean': 100822} for m in COLUMNS}},
                {**data, 65: {m: {'clean': 102401} for m in COLUMNS}}):
        try:
            prepare(bad, early)
        except AssertionError:
            continue
        raise AssertionError('invalid series')


if __name__ == '__main__':
    test(Path(sys.argv[1]) if len(sys.argv) == 2 else None)
    print('FLAT_CURVE_PASS')
