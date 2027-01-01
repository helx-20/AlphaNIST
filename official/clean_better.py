"""Frozen start vs. +1000 or +2000 updates at the same noise and on the same corrected bank."""
from pathlib import Path
import json
import sys
import numpy as np
from clean_panel import parse, digest, CERT, SEEDS, TASKS
from clean_series import cell, index
from clean_pair import classes
from clean_leaders import RUNS
from clean_more import HIGH, TYPES, check
from probe_stats import intervals

PARTS = ('f','w')
NOISE = (.5,1.)
SEED = 135001
CUTS = ('first','last','average')


def compare_actor(root):
    # Only the old F checkpoint already contains the evaluation multiplier.
    from apex_grid import original, NATIVE, load, identical, STD
    path, info = original.source(root,NATIVE)
    assert digest(path) == info['sha'] == HIGH['f'][2]
    assert RUNS[1]['sha'] == HIGH['w'][2]
    actor = load(path)['actor_state_dict']
    old = load(root/RUNS[0]['model'])
    assert old['diagnostic']['source'] == info['sha'] and old['diagnostic']['multiplier'] == .5
    actor[STD].mul_(.5)
    other = old['actor_state_dict']
    assert len(actor) == 27 and actor.keys() == other.keys()
    assert all(identical(actor[k], other[k]) for k in actor)
    return len(actor)


def statistics(groups, success, reps=5000):
    assert success.ndim == 5 and success.shape[2:] == (2,2,2)
    assert len(groups) == len(success) == 25 and success.shape[1] == len(groups[0])
    assert np.isin(success,(-1,0,1)).all()
    # Last three axes are parent, arm, time. One shared resample across all comparisons.
    names = [name+'_'+w for p in PARTS for name in TYPES[p][0] for w in CUTS]
    rng = np.random.default_rng(SEED)
    boot = np.zeros((reps,8))
    slots = 0
    for group, mat in zip(groups, success, strict=True):
        n = np.bincount(group)
        assert len(n)>1 and (n>0).all() and n.sum()==len(mat)
        slots += len(n)
        z = np.column_stack([n, *[np.bincount(group,weights=y) for y in mat.reshape(-1,8).T]])
        for i in range(0,reps,100):
            part = min(100,reps-i)
            subs = rng.integers(0,len(n),size=(part,len(n)))
            # Random denominator stays within each task and bank.
            counts = np.stack([np.bincount(v,minlength=len(n)) for v in subs]).astype(float)
            totals = counts@z
            boot[i:i+part] += totals[:,1:]/totals[:,:1]
    def pack(v):
        a = v.reshape(-1,4,2)
        all_ = np.concatenate((a,a.mean(2,keepdims=True)),axis=2)
        return dict(zip(names, all_.reshape(len(a),12).T,strict=True))
    pts = {k:float(v[0]) for k,v in pack(success.mean((0,1))*100.).items()}
    report = intervals(pts,pack(boot*4.),tuple(pts))
    assert report['family'] == len(names) == 12
    return dict(seed=SEED,draws=reps,distinct=slots,**report)


def measure(root, plans):
    assert len(plans) == 2
    cert = root/'screen130/v1/screen130.json'
    assert digest(cert) == CERT
    screen = json.loads(cert.read_bytes())
    tables = {}
    raw, groups, ref = {}, [], []
    def insert(name, folder, actor, scale, pins=None):
        assert folder.isalnum() and name not in tables
        files = []
        y = np.empty((25,4096),np.int8)
        for k,seed in enumerate(SEEDS[1:]):
            r, ix, f = parse(root/'clean132'/folder/f'{seed}.json',screen,k+1,actor,scale)
            if pins is not None:
                assert r['sha'] == pins[k]
            if not tables:
                ref.append((ix,r['inputs']))
                groups.extend(index(ix))
            assert np.array_equal(ix, ref[k][0])
            # Same initial slot is the pairing unit. Keep exact reset differences visible.
            diff = [i for i,(a,b) in enumerate(zip(ref[k][1],r['inputs'],strict=True)) if a!=b]
            files.append(dict(seed=seed,sha=r['sha'],node=r['node'],gpu=r['device'],mismatch=diff))
            y[k*5:k*5+5] = classes(f).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
        counts = np.bincount(y.ravel(),minlength=4)
        assert counts.sum()==102400 and len(counts)==4
        tables[name] = dict(actor=actor,scale=scale,counts=counts.tolist(),pass_target=bool(counts[0]>=102298),
                            folder=folder,sources=files)
        raw[name] = y
    result = {}
    out = np.empty((25,4096,2,2,2),np.int8)
    for j,(p,plan) in enumerate(zip(PARTS,plans,strict=True)):
        start = RUNS[j]
        assert digest(root/start['model']) == start['sha']
        insert(p,start['key'],start['sha'],1.)
        m = json.loads(plan.read_bytes())
        assert m['part'] == p and m['scale'] == NOISE[j] and len(m['models'])==4
        names,_,ages,_ = TYPES[p]
        for arm,name in enumerate(names):
            before = raw[p]
            a,b = [m['models'][name+str(age)] for age in ages]
            assert a['final']==b['final']
            for k,age in enumerate(ages):
                code = name + str(age)
                spec = m['models'][code]
                sha = check(p,name,age,spec)
                assert len(spec['files'])==5
                insert(code,spec['folder'],sha,NOISE[j],spec['files'])
                after = raw[code]
                out[:,:,j,arm,k] = (after==0).astype(np.int8)-(before==0)
                z = cell(before.ravel(),after.ravel())
                z['tasks'] = {t:cell(before[i::5].ravel(), after[i::5].ravel()) for i,t in enumerate(TASKS)}
                z['by_bank'] = out[:,:,j,arm,k].reshape(5,-1).sum(1).tolist()
                assert sum(z['by_bank']) == sum(q['change'][0] for q in z['tasks'].values()) == z['change'][0]
                result[name+'_'+CUTS[k]] = z
    assert len(tables) == len({t['actor'] for t in tables.values()}) == 10
    stats = statistics(groups,out)
    assert stats['distinct']==37529
    for key,pair in result.items():
        assert abs(stats['items'][key]['pp']-pair['change'][0]/1024)<1e-10
    return dict(screen=CERT,plans=[digest(v) for v in plans],exact_f_tensors=compare_actor(root),
                trials=102400,labels=['success','force','other_safety','timeout'],runs=tables,pairs=result,
                matched_initial=all(not w['mismatch'] for v in tables.values() for w in v['sources']), **stats)


if __name__ == '__main__':
    print(json.dumps(measure(Path(sys.argv[1]), list(map(Path,sys.argv[2:]))),indent=2,allow_nan=False))
