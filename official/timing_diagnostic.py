"""Pre-action timing diagnostics. No calibration or fitting on the evaluation stream."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from cause_risk import network as safety_model, relabel
from five import TASKS
from safety_timing import combined, FROZEN, lead, network, START, WINDOW
from state_risk import digest, load, predict, read

BINS = (.001, .002, .005, .01, .02, .05, .1, .2, .4, .6, .8, .95)


def curve(y,p):
    """Counts and probability means for fixed, left-closed probability bins."""
    assert p.ndim==1 and p.shape==y.shape and y.dtype==np.bool_
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    if not len(p):
        return dict(frames=0,positive=0)
    z = p.astype(np.float64)
    idx = np.searchsorted(BINS,z,side='right')
    size = len(BINS)+1
    freq = np.bincount(idx,minlength=size)
    obs = np.bincount(idx,y,minlength=size)
    expected = np.bincount(idx,z,minlength=size)
    assert freq.sum()==len(y) and obs.sum()==y.sum()
    return dict(frames=len(y),positive=int(y.sum()),probability=float(z.mean()),rate=float(y.mean()),
                brier=float(np.mean((z-y)**2)),ece=float(np.abs(obs-expected).sum()/len(y)),
                bins=[dict(n=int(n),positive=int(o),estimated=float(e/n) if n else None,
                           observed=float(o/n) if n else None) for n,o,e in zip(freq,obs,expected,strict=True)])


def calibration(unsafe,remaining,score):
    assert score.ndim==2 and score.shape==(len(unsafe),2) and unsafe.shape==remaining.shape
    assert remaining.min()>=1 and remaining.max()<=375 and unsafe.dtype==np.bool_
    c,h = score.T
    soon = remaining<=WINDOW
    return dict(safety=curve(unsafe,c),given_safety=curve(soon[unsafe],h[unsafe]),
                product=curve(unsafe&soon,c*h))


def ranks(unsafe, remaining, score, task):
    """Cover the top fraction of eligible frames, with fixed counts in each task."""
    c,h = score.T
    yes = unsafe&(remaining<=WINDOW)
    middle = yes&(remaining>=2)
    assert len(c)==len(task) and len(c)>0
    out = {}
    for fraction in (.0025,.01,.05):
        total = {}
        for name,p in [('safety',c),('mixture',combined(c,h)),('product',c*h)]:
            masks = []
            for j in range(5):
                ids = np.flatnonzero(task==j)
                order = np.argsort(-p[ids],kind='stable')
                masks.append(ids[order[:int(np.ceil(fraction*len(ids)))]])
            selected = np.concatenate(masks)
            hit = np.bincount(task[selected][yes[selected]],minlength=5)
            total[name] = dict(selected=len(selected), safety=int(unsafe[selected].sum()),
                               within8=int(yes[selected].sum()), by_task=hit.tolist(),
                               two_to_eight=int(middle[selected].sum()))
        out[str(fraction)] = total
    return out


def profile(safety, remaining, scores, task, age):
    assert age.min()>=0 and age.shape==task.shape==safety.shape==remaining.shape
    assert np.isin(task,range(5)).all()
    active = age>0
    return dict(bin_edges=list(BINS),all=calibration(safety,remaining,scores),
                eligible=calibration(safety[active],remaining[active],scores[active]),
                tasks={key:calibration(safety[k],remaining[k],scores[k])
                       for j,key in enumerate(TASKS) for k in [active&(task==j)] if k.any()},
                ranking=ranks(safety[active],remaining[active],scores[active],task[active]))


def models(root):
    baseline = root/'StableEqual20.pt'
    assert digest(baseline)==FROZEN
    source = load(baseline)['summary']
    timing = root/'StableAhead8.pt'
    meta = json.loads(timing.with_suffix('.json').read_text())
    assert meta.pop('sha')==digest(timing) and meta==load(timing)['summary']
    assert [r['bank'] for r in meta['train']['sources']]==[source['banks'][0],*source['banks'][3:]]
    assert meta['valid']['sources'][0]['bank']==source['banks'][1]
    return [safety_model(baseline,source),network(timing)],source,digest(timing)


def run(folder):
    nets,ref,stamp = models(folder)
    diag = folder/ref['records'][2]['folder']
    assert digest(diag/'bank.pt')==ref['banks'][2]
    record = json.loads((diag/'index.json').read_text())
    x, y, age, mesh, _ = read(diag,START)
    labels = relabel([diag],y)
    assert labels==ref['labels']['diag']
    score = torch.stack([predict(n,x).softmax(1)[:,1] for n in nets],1).numpy()
    lengths = torch.tensor([n for row in record['trials'] for n in row['length']])
    remaining = lead(lengths)
    assert (age+remaining==lengths.repeat_interleave(lengths)).all()
    task = np.full(len(mesh),-1)
    for j,k in enumerate((6,14,13,8,19)):
        task[mesh.numpy()==k] = j
    return dict(actor=START,safety=FROZEN,timing=stamp,bank=ref['banks'][2],index=digest(diag/'index.json'),
                labels=labels,actions=375,cap=.9,tasks=list(TASKS),
                diagnostic=profile(y.numpy()==1,remaining.numpy(),score,task,age.numpy()))


if __name__=='__main__':
    torch.set_num_threads(3)
    with Path(sys.argv[2]).open('x') as f:
        json.dump(run(Path(sys.argv[1])),f,indent=2,allow_nan=False)
