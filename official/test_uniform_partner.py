"""Check the slot arithmetic with an explicit partner list, including other subperiods."""
import numpy as np
from uniform_partner import compare, metrics


def test():
    rng = np.random.default_rng(8842)
    for _ in range(20):
        full = np.zeros((2, 3, 12), dtype=np.int64)
        part = np.zeros_like(full)
        tape = []
        for rank in range(2):
            for j in range(18):
                slot = rng.integers(12)
                y = rng.integers(3)
                subset = rng.integers(2) == 1
                tape.append((rank, slot, y, subset))
                for a in ((full, part) if subset else (full,)):
                    a[rank, 0, slot] += 1
                    if y:
                        a[rank, y, slot] += 1
        for other in (False, True):
            truth = np.zeros((2, 5, 12))
            for i, (rank, slot, y, subset) in enumerate(tape):
                if not subset or y == 0:
                    continue
                candidate = [int(out == 0) for j, (card, s, out, _) in enumerate(tape)
                             if i != j and slot == s and (card != rank) == other]
                truth[y - 1, :, slot] += [1, not candidate, bool(candidate) and not any(candidate),
                                          any(candidate), np.mean(candidate) if candidate else 0]
            out = compare(part, full, other)
            np.testing.assert_allclose(out, truth)
            np.testing.assert_allclose(out + compare(full - part, full, other), compare(full, full, other))
    h = np.array([[[1], [1], [0]], [[2], [0], [2]]])
    r = metrics(compare(h, h, False).sum(2), 80)
    assert r['safety']['missing'] == 1 and r['safety']['probability'] is None
    assert r['timeout']['probability'] == 0
    assert metrics(compare(h, h, True).sum(2), 80)['all']['missing'] == 0
    try:
        compare(2 * h, h, True)
    except AssertionError:
        pass
    else:
        raise AssertionError('excess counted twice')


if __name__ == '__main__':
    test()
    print('PARTNER_PASS')
