"""Exploratory family of contrasts across the whole extension, never a checkpoint selector."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import verify, STAMP, TASKS
from grow_suite import anchors, label, matched, METHODS, old, source
from long_panel import indicators
from replica_metric import check_slots
from score_bands import sample
from state_risk import digest


def design(end):
    """Pair order: common-time 58, original closed 59, then restarted 59 ... end."""
    assert 59 <= end <= 65
    eye = np.eye(end - 56)
    terms = {}
    for n in range(59, end + 1):
        v = eye[n - 57]
        terms[f'level{n}'] = v
        terms[f'change{n}'] = v - eye[0]
    if end >= 64:
        terms['open_mean'] = eye[2:8].mean(0)
    if end == 65:
        terms['closed_change'] = eye[-1] - eye[1]
        assert len(terms) == 16
    return terms


def assess(y, slots, end, reps):
    """All checkpoints and policies are resampled on exactly the same initial-state slots."""
    assert y.shape == (end - 56, 2, *slots.shape)
    assert slots.ndim == 3 and slots.shape[:2] == (5, 5) and np.isin(y, [0, 1, 2]).all()
    gaps = []
    for outcome in range(3):
        v = (y == outcome).astype(np.int8)
        gaps.append(v[:, 1] - v[:, 0])
    assert not np.any(sum(gaps))
    terms = design(end)
    weights = np.stack(list(terms.values()))
    # First draw all time-specific gaps. Each derived contrast uses the same bootstrap draws.
    base = np.moveaxis(gaps[0], 0, -1)
    boot = 100 * (sample(base, slots, reps) @ weights.T)
    n = slots.size
    net = weights @ gaps[0].sum((1, 2, 3))
    means = 100 * net / n
    radius = float(np.percentile(np.max(abs(boot - means), axis=1), 95))
    results = {}
    for i, (name, w) in enumerate(terms.items()):
        parts = [w @ v.sum((1, 3)) for v in gaps]
        tables = w @ gaps[0].sum((2, 3))
        np.testing.assert_allclose(sum(parts), 0, atol=1.e-8, rtol=0)
        np.testing.assert_allclose([parts[0].sum(), tables.sum()], net[i], atol=1.e-8, rtol=0)
        results[name] = dict(net=float(net[i]), safety=float(parts[1].sum()),
                             timeout=float(parts[2].sum()), tasks=parts[0].tolist(),
                             banks=tables.tolist(), coefficients=w.tolist(),
                             pp=float(means[i]),
                             individual=np.percentile(boot[:, i], [2.5, 97.5]).tolist(),
                             joint=[float(means[i] - radius), float(means[i] + radius)])
    return dict(reps=reps, radius=radius, size=len(terms), comparisons=results)


def read(root, end):
    assert tuple(METHODS) == ('growplain', 'growtree')
    names = [[old(m, n) for m in METHODS] for n in (58, 59)]
    models = anchors(root)
    files = ['global58both.json', 'global59both.json']
    for n in range(59, end + 1):
        pair = [label(m, 1000 * n) for m in METHODS]
        models.update({k: source(root, k) for k in pair})
        names.append(pair)
        files.append(f'grow{n}.json')
    report, panel, slots = matched(root, models, end * 1000)
    check_slots(slots)
    assert len(set(t['sha'] for t in report['training'].values())) == 2 * len(names)
    proof, counts, checks = {}, {}, {}
    for idx, (file, group) in enumerate(zip(files, names, strict=True)):
        path = Path(file)
        r = json.loads(path.read_bytes())
        assert verify(r) == verify(report) and r['manifest'] == STAMP
        assert r['at'] == 1000 * ((58, 59)[idx] if idx < 2 else 57 + idx)
        proof[file] = digest(path)
        for name in group:
            for field in ('training', 'totals'):
                assert r[field][name] == report[field][name]
            for a, b in zip(report['records'], r['records'], strict=True):
                for field in ('models', 'logs'):
                    assert a[field][name] == b[field][name]
            q = {k: int(z.sum()) for k, z in indicators(*panel[name]).items()}
            assert q == r['counts'][name[:-2] if idx < 2 else name]
            counts[name] = q
        if idx >= 2:
            a, b = group
            checks[f'level{57 + idx}'] = r['pairs'][b + '_minus_' + a]['outcomes']['clean']
            for current, original in zip(group, names[0], strict=True):
                assert report['training'][current]['parent'] == report['training'][original]['sha']
    y = np.stack([np.stack([panel[name][0] for name in group]) for group in names])
    return y, slots, names, proof, counts, checks


def run(root, end=65, reps=5000):
    assert 59 <= end <= 65
    y, slots, names, proof, counts, checks = read(root, end)
    output = assess(y, slots, end, reps)
    for key, record in checks.items():
        c = output['comparisons'][key]
        assert c['net'] == record['net'] and c['tasks'] == record['by_task'] and c['banks'] == record['by_bank']
        np.testing.assert_allclose(c['pp'], record['macro']['pp'], atol=1.e-9, rtol=0)
        if reps == 5000:
            np.testing.assert_allclose(c['individual'], record['macro']['interval'], atol=1.e-9, rtol=0)
    return dict(end=end * 1000, complete=end == 65, manifest=STAMP, tasks=list(TASKS),
                trials=int(slots.size), slots=37530, sources=proof, order=names,
                counts=counts, **output)


if __name__ == '__main__':
    torch.set_num_threads(2)
    assert len(sys.argv) in (2, 3)
    print(json.dumps(run(Path(sys.argv[1]), *map(int, sys.argv[2:])), indent=2, allow_nan=False))
