"""Project completed independent pairs onto the development bank without changing selection."""
from pathlib import Path
import json
import sys

import numpy as np

from five import TASKS
from joint_compare import verified
from search_scoring import SCREEN, audit, contrasts
from state_risk import digest

START = '95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
EVAL = '310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
LOCKS = {
    'searchScreen': '5160e6044c0548114c27cb0a7be77039971bb5072089bb8c068ac3cadab77da2',
    'parallelStudy': 'aa89f0bd7ffe8db842b88e4a51448f2371a14968f912a3c8c3856a481e7fc0b1',
    'variantStudy': '21a8cdd8eef6de99866521098ced5c846f72d42b8ceac863017880327179cd28',
    'confirm45': '795ad9f110ba515c319e405d599999aa671ded56c2074572834f184cd07df9c7',
    'confirmHistory45': '96ceb33e410f14894749a2872b585fc3b0eff3007bf770b0420f0406f0754bcc',
    'confirmScore49': '8506378c736281e97c6c546420d3d7a7275791913a0f2294d7377eee7a4c2544',
    'confirmVariants52': '633c41ca6fe3c2e8162b88a9cd8415be1f7e0d34636636345a74f7275c5d8ceb',
}
# The per-action split and history screens on the second host are engineering repeats.
# Only already published pairs may be evaluated here.
DESIGN = {
    'original': [('mean', 'searchScreen', 'confirm45', (70, 72))],
    'parallel': [('history', 'parallelStudy', 'confirmHistory45', (74, 76)),
                 ('score', 'parallelStudy', 'confirmScore49', (78, 80)),
                 ('thin', 'variantStudy', 'confirmVariants52', (82, 84))],
}


def read(key):
    path = Path(key + '.json')
    assert digest(path) == LOCKS[key]
    return json.loads(path.read_text())


def pair(ctrl, method, seed, name):
    for train, label in [(ctrl, 'ordinary'), (method, name)]:
        assert train['stem'] == f'Search{label.capitalize()}S{seed}U1000'
        assert train['entropy'] == 0 and train['updates'] == 1000
        assert train['solver_faults'] == 0 and train['total']['steps'] == 262144000
        assert [r['seed'] for r in train['ranks']] == [seed, seed+1]
    assert ctrl['initial_lr'] == method['initial_lr']
    assert ctrl['model']['sha'] != method['model']['sha']
    for a, b in zip(ctrl['ranks'], method['ranks'], strict=True):
        assert all(a[k] == b[k] for k in ('bank', 'initial', 'material'))


def sources(host):
    training, reference, held, stamps = {}, {}, {}, {}
    for m, src, key, seeds in DESIGN[host]:
        screen, report = read(src), read(key)
        stamps.update({k: LOCKS[k] for k in (src, key)})
        assert screen['tasks'] == report['tasks'] == list(TASKS)
        assert screen['evaluation']['bank'] == SCREEN
        assert screen['evaluation']['models']['start']['sha'] == START
        assert report['plan']['method'] == m and report['plan']['start'] == START
        assert report['plan']['first_seeds'] == list(seeds)
        assert report['result']['trials_per_model'] == 81920
        t = screen['training']
        pair(t['ordinary'], t[m], 66, m)
        for label in ('ordinary', m):
            ref = screen['evaluation']['models'][label]
            assert t[label]['model']['sha'] == ref['sha']
            assert training.setdefault(label, t[label]) == t[label]
            assert reference.setdefault(label, ref) == ref
        for j, seed in enumerate(seeds, 1):
            x, y = [report['training'][a+str(j)] for a in ('c', 'm')]
            assert x['start'] == y['start'] == START
            pair(x, y, seed, m)
            assert seed not in held
            training['c'+str(seed)] = x
            training['m'+str(seed)] = y
            net = report['result']['net_success'][j-1]
            held[seed] = dict(method=m, net=net, pp=100 * net / 81920)
    return training, reference, held, stamps


def checked_log(name, log, train, record, summary, host):
    lines = log.splitlines()
    def one(prefix):
        x, = [s for s in lines if s.startswith(prefix + ' ')]
        return x.split()
    gpu = one('REVISIT')[2]
    assert int(gpu) in range(8 if host=='parallel' else 2)
    assert one('REVISIT')[1:] == [name, gpu, train['model']['sha'], train['log'], SCREEN, EVAL]
    card = '4090 D' if host == 'parallel' else '4090'
    s, = [s for s in lines if s.startswith('EVAL_START ')]
    assert s.startswith(f'EVAL_START {gpu} NVIDIA GeForce RTX {card},')
    assert s.endswith('/model_54000.pt')
    assert one('EVAL_FILES')[1:] == [name, record, summary]
    assert one('EVAL_VERIFIED')[1:] == [name, gpu]
    assert sum(s.startswith('EVAL_DONE 2560 ') for s in lines) == 8
    return int(gpu)


def calculate(y, slots, held, reps=5000):
    """Represent every result in both success counts and paired percentage points."""
    c = y['ordinary'].astype(float)
    assert all(z.shape == slots.shape == (5, 4096) and np.isin(z, (0, 1)).all()
               for z in y.values())
    rows, delta, by_method = [], {}, {}
    for seed, h in held.items():
        method, s = h['method'], str(seed)
        a, b = y['c'+s].astype(float), y['m'+s].astype(float)
        d = y[method].astype(float)
        gap = b-a
        delta['ordinary_'+s] = a-c
        delta['method_'+s] = d-b
        delta['gap_'+s] = gap
        # Original difference minus the new paired difference, on identical trial slots.
        shrink = (d-c)-gap
        assert np.array_equal(shrink, (a-c)+(d-b))
        assert abs(100*h['net']/81920-h['pp']) < 1.e-12
        by_method.setdefault(method, []).append(s)
        rows.append(dict(seed=seed, method=method, ordinary=int(a.sum()), candidate=int(b.sum()),
                         won=int((gap>0).sum()), lost=int((gap<0).sum()), net=int(gap.sum()),
                         initial_net=int((d-c).sum()), change_ordinary=int((a-c).sum()),
                         change_candidate=int((d-b).sum()), shrink=int(shrink.sum()),
                         held_net=h['net'], held_pp=h['pp'], same_policy_gap_shift_pp=100*gap.mean()-h['pp']))
    average = lambda keys: np.mean([delta[k] for k in keys], axis=0)
    delta['ordinary_all'] = average(['ordinary_'+str(seed) for seed in held])
    for m, seeds in by_method.items():
        assert len(seeds) == 2
        delta['base_'+m] = y[m].astype(float)-c
        for k in ('ordinary', 'method', 'gap'):
            delta[k+'_'+m] = average([k+'_'+s for s in seeds])
        # contrasts requires observations bounded by one. Restore units after joint resampling.
        delta['shrink_'+m] = (delta['base_'+m]-delta['gap_'+m])/2
    stats = contrasts(np.stack(list(delta.values()), axis=-1)[None], slots[None], list(delta), reps)
    for k, item in stats.items():
        if k.startswith('shrink_'):
            for r in item.values():
                r['pp'] *= 2
                r['interval'] = [v*2 for v in r['interval']]
    for m in by_method:
        for key in stats['base_'+m]:
            v = lambda k: stats[k+'_'+m][key]['pp']
            assert abs(v('shrink') - v('ordinary') - v('method')) < 1.e-10
    counts = [row['ordinary'] for row in rows]
    return dict(reference=int(c.sum()), other_mean=float(np.mean(counts)),
                other_above=int((np.asarray(counts)>c.sum()).sum()), rows=rows, effects=stats)

def validate(root, host, full=False):
    train, ref, held, stamps = sources(host)
    folder = root/'revisit53'
    models, logs = {}, {}
    for k, t in train.items():
        name = t['stem']
        path = Path(name+'.log')
        ckpt = verified(path, 54000)
        assert digest(path)==t['log'] and digest(ckpt)==t['model']['sha']
        if full or k in ref:
            models[k] = (name, ckpt)
    summary, y, slots = audit(folder, 8741, models)
    for k, r in summary['models'].items():
        t = train[k]
        if k in ref:
            assert all(ref[k][field]==v for field, v in r.items())
        else:
            name = t['stem']
            log = Path('quick-revisit-'+name+'.log')
            stamp = digest(folder/(name+'-summary.json'))
            gpu = checked_log(name, log.read_text(), t, r['record'], stamp, host)
            logs[k] = dict(gpu=gpu, summary=stamp, log=digest(log))
    if not full:
        return dict(host=host, checked=len(train), stored=len(ref), records=stamps)
    assert len(logs)==2*len(held)
    values = calculate(y, slots, held)
    return dict(host=host, diagnostic_only=True, tasks=list(TASKS), sources=stamps,
                evaluation=summary, logs=logs, **values)


if __name__ == '__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('check', 'report')
    out = validate(Path(sys.argv[1]), sys.argv[2], sys.argv[3]=='report')
    print(json.dumps(out, indent=2, allow_nan=False))
