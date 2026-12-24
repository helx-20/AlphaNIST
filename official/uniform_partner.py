"""Same-slot outcome mixing in uniform PPO logs, reweighted under archived reset laws."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

METHODS = ('pooltree', 'flowplain', 'flowtree', 'histplain', 'histtree', 'histlight', 'flatplain')
KINDS = ('all', 'safety', 'timeout')
SOURCES = ('same', 'other')
FIELDS = ('failures', 'unmatched', 'never_succeeded', 'some_success', 'partner_success')


def compare(period, whole, other):
    """Each failure contributes once. The random partner is selected within rank and slot."""
    assert period.ndim == 3 and period.shape[:2] == (2, 3) and period.shape == whole.shape
    for x in (period, whole, whole - period):
        assert x.dtype.kind == 'i' and x.min() >= 0 and (x[:, 0] >= x[:, 1] + x[:, 2]).all()
    count, safe, timeout = (whole[::-1] if other else whole).transpose(1, 0, 2)
    number = count - int(not other)
    success = count - safe - timeout
    share = np.divide(success, number, out=np.zeros_like(success, dtype=float), where=number > 0)
    failures = period[:, 1:]
    used = failures.sum(1) > 0
    assert (number[used] >= 0).all() and (share[used] <= 1).all()
    group = np.stack((np.ones_like(count), number == 0, (number > 0) & (success == 0),
                      success > 0, share), axis=1)
    total = sum(f[:, None] * z for f, z in zip(failures, group, strict=True))
    assert (total[:, 0] == total[:, 1:4].sum(1)).all()
    assert (total[:, 3] >= total[:, 4]).all()
    return total


def metrics(a, steps):
    assert a.shape == (2, 5) and (a >= 0).all() and steps > 0
    result = {}
    for k, v in zip(KINDS, (a.sum(0), *a), strict=True):
        f, miss, negative, pos, mix = v
        assert abs(f - miss - negative - pos) < 1.e-5 and pos >= mix - 1.e-8
        result[k] = dict(raw=dict(zip(FIELDS, v.tolist(), strict=True)),
                         per_step=(10000 * v / steps).tolist(),
                         missing=float(miss / f) if f > 0 else None,
                         mixed_share=float(pos / (f - miss)) if f > miss else None,
                         probability=float(mix / (f - miss)) if f > miss else None)
    return result


def histograms(common, rec, seeds, size):
    h = np.zeros((2, 3, size), dtype=np.int64)
    for i, (s, r) in enumerate(zip(seeds, rec['ranks'], strict=True)):
        assert r['seed'] == s
        a, b = r['begin'], r['end']
        x = common[s][1]
        slots = x['slots']
        j = x['where']
        included = (j >= a) & (j < b)
        h[i, 0] = np.bincount(slots[a:b], minlength=size)
        for k in (1, 2):
            where = j[included & (x['safety'] == 2 - k)]
            h[i, k] = np.bincount(slots[where], minlength=size)
    return h


def process(common, donors, basis, ref):
    from uniform_transfer import SEEDS, SIZE, batches
    pieces = []
    full = np.zeros((2, 3, SIZE), dtype=np.int64)
    steps = 0
    for (r, h), truth, block in zip(batches(common, donors, basis['first'], basis['last']),
                                    basis['periods'], ref['blocks'], strict=True):
        assert r == truth and r['first'] == block['first'] and r['last'] == block['last']
        by_rank = histograms(common, r, SEEDS, SIZE)
        assert np.array_equal(h, by_rank.sum(0))
        pieces.append((by_rank, r['versions'], block))
        full += by_rank
        steps += block['steps']
    assert sha256(full.sum(0).astype('<i8').tobytes()).hexdigest() == basis['tally']
    assert full[:, 0].sum() == basis['starts']
    totals = {m: np.zeros((2, 2, len(FIELDS))) for m in METHODS}
    for period, versions, block in pieces:
        feature = np.stack([compare(period, full, s == 'other') for s in SOURCES])
        for m in METHODS:
            q = donors[m][1][versions[m]]
            raw = feature @ (SIZE * q)
            assert min(q) > 0 and abs(q.sum() - 1) < 1.e-9
            a = block['moments'][m]
            for v in raw:
                np.testing.assert_allclose(v[:, 0], a[1:3], rtol=1.e-10, atol=1.e-7)
            if block['steps']:
                assert a[3] > 0
                totals[m] += raw * (block['steps'] / a[3])
            else:
                assert not np.any(raw) and not a[3]
    results = {}
    for m in METHODS:
        prev = ref['methods'][m]['equal_steps']
        assert abs(prev['totals'][3] - steps) < 1.e-5
        result = {}
        for tag, z in zip(SOURCES, totals[m], strict=True):
            part = metrics(z, steps)
            for i, k in enumerate(KINDS):
                assert abs(part[k]['per_step'][0] - prev['per_10k'][i]) < 1.e-9
            result[tag] = part
        results[m] = result
    return dict(starts=basis['starts'], steps=steps, dropped=basis['discarded'],
                by_rank=full.sum(2).tolist(), periods=len(pieces), methods=results)


def run(folder, source):
    import torch
    from uniform_transfer import inputs, readings, digest
    torch.set_num_threads(2)
    a, b = source / 'uniformTransfer63.json', source / 'uniformBudget63.json'
    data, budget = [json.loads(x.read_bytes()) for x in (a, b)]
    assert budget['source'] == digest(a) and data['budget'] == budget['budget'] == 5000
    assert list(data['windows']) == list(budget['windows']) == list(map(str, range(55, 60)))
    _, _, p, q = inputs(folder)
    common, donors, sources = readings(folder, 5000, p, q)
    assert sources == data['sources'] and set(donors) == set(METHODS)
    windows = {k: process(common, donors, w, budget['windows'][k]) for k, w in data['windows'].items()}
    return dict(transfer=digest(a), budget=digest(b), metrics=list(FIELDS), windows=windows)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))
