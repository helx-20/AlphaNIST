"""Separate the effect of having an auxiliary signal from refitting the original risk."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from peak_refresh import ARMS, network, read, RISK, BASE, FIRST, signature, digest
from peak_head import key, scores, hidden
from critical_coverage import groupmean, restore, value, predict
from peak_yield import terms, TYPES, METRICS

FROZEN = ('prior', 'base', 'half_any', 'half_run')
MEMBERS = FROZEN + tuple('fresh_' + arm for arm in ARMS)
PAIRS = [(k, 'prior') for k in MEMBERS[1:]] + [('fresh_' + k, 'fresh_base') for k in ('dense', 'joint')]


def panels(block, unit, c, score, history):
    assert set(score) == set(history) == set(MEMBERS)
    assert np.all((c['y'] != 0) | ~c['contact'])
    n = len(unit)
    t = c['n'].astype(float)
    f = {'failure': (c['y'] != 0).astype(float), 'contact': c['contact'].astype(float)}
    sets, inv = np.unique(unit, return_inverse=True)
    group = np.full(len(sets), -1, dtype=int)
    group[inv] = block
    assert np.array_equal(group[inv], block)
    z = {}
    for a, table in history.items():
        fixed = groupmean(score[a], unit)
        q = table['proposal']
        for kind in TYPES:
            v, d = terms(fixed, f[kind], t, block)
            p = f[kind].mean()
            b = q[kind]
            assert np.allclose(v, (b['drawn'], b['drawn'] / q['cost'],
                                   b['ratio'] * t.mean() * p * (1 - p)), atol=1.e-12, rtol=1.e-10)
            # Repeated occurrences of the same start are resampled together.
            g = np.zeros((len(sets), 3))
            np.add.at(g, inv, d)
            assert all(np.abs(g[group == s].sum(0)).max() < 1.e-9 for s in np.unique(group))
            z[a, kind] = (v, g)
    labels, center, linear = [], [], []
    for a, ref in PAIRS:
        for kind in TYPES:
            x, dx = z[a, kind]
            y, dy = z[ref, kind]
            labels += ['.'.join((a, ref, kind, m)) for m in METRICS]
            center.extend([1.e4 * (x[0] - y[0]), 1.e6 * (x[1] - y[1]), 100 * (x[2] / y[2] - 1)])
            linear.extend([1.e4 * (dx[:, 0] - dy[:, 0]), 1.e6 * (dx[:, 1] - dy[:, 1]),
                           100 / y[2] * (dx[:, 2] - x[2] / y[2] * dy[:, 2])])
    assert len(set(labels)) == len(labels) == 48
    return labels, np.array(center), np.column_stack(linear), n


def simultaneous(labels, vals, d, seed, count=10000):
    se = np.linalg.norm(d, axis=0)
    ok = se > 1.e-12
    assert len(se) == len(vals) == len(labels) and np.isfinite(d).all() and np.isfinite(vals).all()
    rng = np.random.default_rng(seed)
    maxima = []
    if ok.any():
        w = d[:, ok] / se[ok]
        for i in range(0, count, 64):
            signs = rng.integers(2, size=(min(64, count-i), len(d)), dtype=np.int8)*2-1
            maxima.extend(np.abs(signs @ w).max(1))
    k = np.quantile(maxima, .95, method='higher') if maxima else 0.
    return dict(count=count, seed=seed, critical=k, units=len(d), items={
        l:dict(diff=x, se=s, interval=[x-k*s, x+k*s], variable=b)
        for l, x, s, b in zip(labels, vals, se, ok, strict=True)})


@torch.no_grad()
def run(root):
    files = ['peakChoices125.json', 'peakRefreshCheck125.json', 'peakFit125.json',
             'peakRefresh125.json', 'peakAudit125formal.json']
    hashes = {p:digest(BASE/p) for p in files}
    old, new, fit, refresh, raw = (json.loads((BASE/p).read_bytes()) for p in files)
    assert old['fit'] == hashes[files[2]] and new['fit'] == hashes[files[3]]
    assert old['paired_algorithm'] == digest(BASE/'peak_yield.py')
    assert raw['version'] == refresh['version']
    assert hashes[files[4]] == fit['archive'] == refresh['source']
    x, c, log = read(root, 'formal', raw['version'], raw['gpu'])
    assert raw == log and key(x[:FIRST]) == fit['features']
    net, sha = network(root, 100)
    assert sha == RISK == fit['risk'] == refresh['prior']
    assert signature(net.state_dict()) == refresh['base']
    path = root/'peak125'
    hf = path/('heads'+raw['version']+'.npz')
    nf = path/('refresh'+raw['version']+'.npz')
    assert fit['sha'] == digest(hf) and refresh['sha'] == digest(nf)
    with np.load(hf, allow_pickle=False) as z:
        heads = {k: torch.from_numpy(z[k]) for k in z.files}
    assert {k:key(v) for k,v in heads.items()} == fit['params']
    nets = {}
    with np.load(nf, allow_pickle=False) as z:
        for arm in ARMS:
            model = deepcopy(net)
            model.load_state_dict({key:torch.from_numpy(z[arm+'.'+key]) for key in net.state_dict()})
            assert signature(model.state_dict()) == refresh['trained'][arm]
            nets[arm] = model.eval()

    def sample(name, obs, flags, unit, strata, seed):
        frozen = scores(*hidden(net, obs), heads)
        score = {a:frozen[a] for a in FROZEN}
        history = {a:old[name]['methods'][a] for a in FROZEN}
        for a in ARMS:
            score['fresh_'+a] = predict(nets[a], obs).softmax(1)[:, 1:].double().sum(1).numpy()
            history['fresh_'+a] = new[name]['table'][a]
        labels, vals, d, count = panels(strata, unit, flags, score, history)
        return dict(n=count, **simultaneous(labels, vals, d, seed))

    t = {k:a[FIRST:] for k,a in c.items()}
    m = sample('primary', x[FIRST:], t, np.arange(40960), t['task'], 1257329)
    u, z, archive = restore(root)
    assert archive == old['test'] == new['other']
    v = dict(contact=u['code']==1, y=np.select([u['code']==0, u['code']==4], [0, 2], 1), n=u['frames'])
    tr = sample('transfer', z, v, u['unit'], u['bank']*5+u['task'], 1257429)
    assert m['units'] == 40960 and tr['units'] == 37530 and tr['n'] == 102400
    return value(dict(primary=m, transfer=tr, inputs=hashes, script=digest(Path(__file__))))


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
