"""Compare scores by outcomes of already recorded stochastic continuations."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from drift_plan import LANES, ROUNDS
from drift_precision import inputs
from drift_report import check_replay, check_stream
from drift_source import bindings
from five import TASKS
from safety_timing import combined
from state_risk import digest, load, predict
from timing_calibration import calibrated, fixed_input, LOCK
from timing_diagnostic import models


def aggregate(keys, length, unsafe, timeout):
    """Average at each source over the unordered pairs of its actual continuations."""
    assert keys.ndim == 1 and length.shape == unsafe.shape == timeout.shape == (len(keys),2)
    assert length.dtype.kind in 'iu' and (length>0).all()
    assert unsafe.dtype == timeout.dtype == bool and not (unsafe & timeout).any()
    unit,first,rev,mult = np.unique(keys,return_index=True,return_inverse=True,return_counts=True)
    rev = rev.ravel()
    def total(x):
        return np.bincount(rev,weights=x.sum(1),minlength=len(unit))
    n = mult*2
    z = total(unsafe)
    slow = total(timeout)
    k = z+slow
    mixed = 2*k*(n-k)/(n*(n-1))
    two_bad = k*(k-1)/(n*(n-1))
    clean = (n-k)*(n-k-1)/(n*(n-1))
    np.testing.assert_allclose(mixed+two_bad+clean,1,atol=1e-14,rtol=0)
    steps = total(length)
    return first,rev,dict(n=n,steps=steps,unsafe=z,timeout=slow,failed=k,
                          mixed=mixed,both=two_bad,clean=clean)


def rankings(scores,curves):
    out = {}
    for tag,array in [('',scores),('adjusted_',calibrated(scores,curves))]:
        c,h = array.T
        out[tag+'safety'] = c
        out[tag+'mixture'] = combined(c,h)
        out[tag+'product'] = c*h
    return out


def select(group, scores, div):
    assert div in (2,4) and group.shape == scores.shape and group.ndim == 1
    assert np.isfinite(scores).all() and (scores>=0).all() and (scores<=1).all()
    assert group.min() >= 0 and group.max() < ROUNDS*5
    qty = np.bincount(group,minlength=ROUNDS*5)
    rank = np.lexsort((np.arange(len(group)),-scores,group))
    pos = np.arange(len(rank))-(qty.cumsum()-qty)[group[rank]]
    pick = np.zeros(len(group),dtype=bool)
    pick[rank] = pos*div < qty[group[rank]]
    assert np.array_equal(np.bincount(group[pick],minlength=len(qty)),(qty+div-1)//div)
    return pick


def describe(x,mask):
    steps = x['steps'][mask]
    n = x['n'][mask]
    weight = 2./n
    count = len(n)
    assert count and (n>=2).all()
    raw = dict(trials=int(n.sum()),actions=int(steps.sum()))
    pair = dict(actions=float(steps@weight),trials=2*count)
    for k in ('unsafe','timeout','failed'):
        raw[k] = int(x[k][mask].sum())
        raw[k+'_per_10k'] = raw[k]*1.e4/raw['actions']
        pair[k] = float(x[k][mask]@weight)
        pair[k+'_per_10k'] = pair[k]*1.e4/pair['actions']
    for k in ('mixed','both','clean'):
        pair[k] = float(x[k][mask].mean())
    pair['mixed_per_10k'] = pair['mixed']*1.e4*count/pair['actions']
    assert abs(pair['mixed']+2*pair['both']-pair['failed']/count)<1.e-10
    return dict(frames=count,mixed_observed=int((x['mixed'][mask]>0).sum()),
                equal_pairs=pair,raw=raw)


def slot_intervals(x,slot,choices,reps=2000):
    """Conditional on the observed set of frames and the selected rankings."""
    keys = list(choices)
    assert keys[0] == 'safety' and reps%50 == 0
    rng = np.random.default_rng(90821)
    _,inv = np.unique(slot,return_inverse=True)
    inv = inv.ravel()
    n = int(inv.max())+1
    # Report changes in discordant pairs and all failures per 10k continuation steps.
    totals = np.zeros((n,len(keys),3))
    values = np.stack((2*x['steps']/x['n'],x['mixed'],2*x['failed']/x['n']),axis=1)
    for j,k in enumerate(keys):
        idx = choices[k]
        np.add.at(totals[:,j],inv[idx],values[idx])
    sample = np.empty((reps+1,len(keys),3))
    sample[0] = totals.sum(0)
    for b in range(0,reps,50):
        draw = rng.integers(0,n,size=(50,n))
        weights = np.stack([np.bincount(p,minlength=n) for p in draw])
        sample[1+b:51+b] = (weights@totals.reshape(n,-1)).reshape(50,len(keys),3)
    assert (sample[:,:,0]>0).all()
    values = 1.e4*sample[:,:,1:]/sample[:,:,:1]
    gap = values-values[:,0:1]
    return {k:{name:dict(change=float(gap[0,j,col]),
                        interval=np.percentile(gap[1:,j,col],[2.5,97.5]).tolist())
               for col,name in enumerate(('mixed_per_10k','failed_per_10k'))}
            for j,k in enumerate(keys)}


def measure(x,slot,task,choices):
    base = choices['safety']
    if len(choices) > 1:
        paired = slot_intervals(x,slot,choices)
    out = {}
    for k,m in choices.items():
        assert m.sum() == base.sum()
        row = describe(x,m)
        row.update(shared=int((base&m).sum()),slots=len(np.unique(slot[m])),
                   tasks={s:describe(x,m&(task==i)) for i,s in enumerate(TASKS)})
        if len(choices)>1:
            row['versus_safety'] = paired[k]
            for a,c in paired[k].items():
                assert abs(c['change']-(row['equal_pairs'][a]-out.get('safety',row)['equal_pairs'][a]))<1e-9
        out[k] = row
    return out


@torch.inference_mode()
def run(root,it,curves):
    lock = fixed_input(curves)
    folder = root/'balanced20'/f'drift{it}'
    cfg,model,panel,_,_ = bindings(root,it)
    name = Path(__file__).with_name(f'drift{it}.json')
    report = json.loads(name.read_text())
    assert report['config']==cfg and digest(model)==cfg['sha']
    assert lock['diagnostics']['uncapped']==cfg['panel']
    source,gate = folder/'sources.pt',folder/'gate.pt'
    assert report['sources']==digest(source) and report['replay']==digest(gate)
    d,z = load(source),load(gate)
    assert z['cfg']==d['cfg']==cfg and z['source']==report['sources']
    assert d['signature']==z['signature']==report['original_signature']
    _,slot,age,_ = check_stream(d,load(panel)['bank']['cells'].long())
    length,unsafe,timeout = check_replay(z,age)
    feat,r,l = inputs(d)
    keys = (r*LANES+l).numpy()
    first,rev,x = aggregate(keys,length.numpy(),unsafe.numpy(),timeout.numpy())
    assert torch.equal(feat,feat[first][rev]) and torch.equal(slot,slot[first][rev])
    net,_,sha = models(root/'rollouts')
    assert sha==lock['timing'] and cfg['score_sha']['equal']==lock['base']
    scores = torch.stack([predict(m,feat[first]).softmax(1)[:,1] for m in net],1)
    diff = float((scores[:,0]-d['scores'][r[first],l[first],1]).abs().max())
    assert diff <= .002
    rank = rankings(scores.numpy(),lock['curves'])
    slot = slot[first].numpy()
    task = d['tickets'][first,2].long().numpy()
    ij = r[first].numpy()*5+task
    out = {}
    for div in (4,2):
        take = {key:select(ij,value,div) for key,value in rank.items()}
        assert np.array_equal(take['safety'],take['adjusted_safety'])
        out[str(div)] = measure(x,slot,task,take)
    return dict(iteration=it,policy=cfg['sha'],report=digest(name),safety=lock['base'],
                timing=sha,calibration=LOCK,max_score_error=diff,
                groups=len(np.unique(ij)),distinct_slots=len(np.unique(slot)),
                all_frames=describe(x,np.ones(len(first),dtype=bool)),selection=out)


if __name__ == '__main__':
    torch.set_num_threads(2)
    p = Path(sys.argv[1])
    curves = Path(sys.argv[2])
    print(json.dumps([run(p,it,curves) for it in (53000,54000,59000)],indent=2,allow_nan=False))
