"""Joint intervals for 11 fixed policies over the same eight five-bank checkpoints."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import clock_panel
import force_panel
import seven_panel
import wide_panel
from probe_stats import intervals
from seven_stats import draw_by_task
from seven_panel import BASE, digest

METHODS = ('P','M','MR','V','VR','C','CR','D','DR','F','A')
AGES = tuple(range(85,93))
PAIRS = tuple(combinations(METHODS,2))
SEED = 972408
N = 102400


def differences(x):
    assert x.shape[-1] == len(METHODS)
    v = {m:x[...,i] for i,m in enumerate(METHODS)}
    return {a+'_'+b:v[a]-v[b] for a,b in PAIRS}


def gap_ranges(avg,items):
    """All edge intervals are simultaneous. Include zero for comparison with self."""
    assert set(items) == {l+'_'+r for l,r in PAIRS}
    assert set(avg) == set(METHODS)
    if any(v['joint'] is None for v in items.values()):
        return None
    out = {}
    for m in METHODS:
        bounds = {m:(0.,0.)}
        for (l,r) in PAIRS:
            row = items[l+'_'+r]
            a,b = row['joint']
            assert a <= row['pp'] <= b
            assert abs(row['pp']-(avg[l]-avg[r])) < 1.e-10
            if m == l:
                bounds[r] = (-b,-a)
            elif m == r:
                bounds[l] = (a,b)
        assert set(bounds) == set(METHODS)
        low,high = np.max(list(bounds.values()),axis=0)
        gap = max(avg.values())-avg[m]
        assert 0 <= low <= gap+1.e-10 and gap <= high+1.e-10
        out[m] = dict(distance=gap,joint=[low,high],excluded_by=[j for j,(u,_) in bounds.items() if u>0])
    return out


def analyze(outcomes,slots,reps=5000):
    assert outcomes.shape == (*slots.shape,8,11)
    assert np.isin(outcomes,[0,1,2]).all() and slots.shape[:2] == (5,5)
    assert slots.dtype.kind in 'iu'
    ns = slots.size
    totals = np.stack([(outcomes==v).sum(axis=(0,2)) for v in range(3)])
    assert totals.shape == (3,5,8,11) and (totals.sum(0)==ns//5).all()
    point = totals[0].sum(0).mean(0)*(100./ns)
    avg = dict(zip(METHODS,point,strict=True))
    clean = (outcomes==0).reshape(*slots.shape,88)
    sample = draw_by_task(clean,slots,reps,seed=SEED).mean(0).reshape(reps,8,11).mean(1)
    v = differences(point)
    table = intervals(v,differences(sample),list(v))
    assert table['family'] == 55
    gaps = gap_ranges(avg,table['items'])
    return dict(**table,gaps=gaps,average=avg,ages=AGES,methods=METHODS,seed=SEED,draws=reps,
                counts=totals.tolist(),classes=['success','safety','timeout'],
                trials=ns,slots=sum(len(np.unique(u)) for bank in slots for u in bank))


def inputs(a):
    assert a in AGES
    anchor = ('clock',clock_panel) if a <= 88 else ('seven',seven_panel)
    return (anchor,('wide',wide_panel),('force',force_panel))


def read_age(root,a):
    """Verify the original per-trial sources and compare each panel to its archived copy."""
    files,seen,models,marks = {},{},{},{}
    slots = None
    for stem,module in inputs(a):
        fn = Path(f'{stem}Point{a}.json')
        files[fn.name] = digest(fn)
        assert files[fn.name] == digest(Path(__file__).resolve().parent/fn.name)
        point,panel,index = module.collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False)) == json.loads(fn.read_bytes())
        assert point['at'] == 1000*a and point['trials'] == N and point['slots'] == 37530
        assert point['order'][0] == BASE and tuple(panel)[0] == 'start'
        assert len(point['records']) == 5 and panel.keys() >= {'P','M','MR'}
        if slots is None:
            slots = index.copy()
        np.testing.assert_array_equal(slots,index)
        for m,label in zip(panel,point['order'],strict=True):
            if m == 'PR':  # Only the first half exists for this control.
                assert stem == 'clock'
                continue
            assert m == 'start' or m in METHODS
            v = panel[m]
            outcome = v['safety'].astype(np.int8)+2*v['timeout'].astype(np.int8)
            assert np.array_equal(outcome==0,v['clean'])
            assert np.isin(outcome,[0,1,2]).all()
            assert outcome.shape == slots.shape
            hashes = (label,point['training'][label]['sha'])
            assert hashes == models.setdefault(m,hashes)
            np.testing.assert_array_equal(seen.setdefault(m,outcome),outcome)
            marks[m] = marks.get(m,0)+1
    assert set(seen)=={'start',*METHODS}
    assert all(v==(3 if m in ('start','P','M','MR') else 1) for m,v in marks.items())
    return seen,slots,models,files


def run(root):
    allfiles,paths,known,raw = {},{},set(),[]
    reference = slots = None
    for age in AGES:
        y,index,models,files = read_age(root,age)
        if slots is None:
            reference = y['start']
            slots = index.copy()
            start = models['start']
        np.testing.assert_array_equal(slots,index)
        np.testing.assert_array_equal(reference,y['start'])
        assert start == models['start']
        for m in METHODS:
            name,sha = models[m]
            assert name not in paths and sha not in known and sha!=start[1]
            known.add(sha)
            paths[name] = sha
        raw.append(np.stack([y[m] for m in METHODS],axis=-1))
        allfiles.update(files)
    out = analyze(np.stack(raw,axis=-2),slots)
    assert out['trials']==N and out['slots']==37530 and len(paths)==88 and len(allfiles)==24
    return dict(**out,inputs=allfiles,models=paths,start=start)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
