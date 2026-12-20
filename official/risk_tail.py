"""Paired diagnostic failure rates in the task-specific highest risk decile."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from state_risk import load, digest, Risk, read, predict, auc
from slot_interval import resample
from five import TASKS


def tail_draws(slots, scores, failed, seed, reps):
    # With unit costs, q = 0.5 * uniform + 0.5 * top decile.
    _, a = resample(slots, scores, failed, np.ones(len(slots)),
                    np.random.default_rng(seed), reps)
    high = 2*a[:, 2] - a[:, 0]
    assert np.all((high >= -1e-10) & (high <= 1+1e-10))
    return high


def compare_rates(a, b):
    delta = 100*(b-a)
    return dict(old=float(a[0]), new=float(b[0]), change_pp=float(delta[0]),
                interval_pp=np.percentile(delta[1:], [2.5,97.5]).tolist())


@torch.no_grad()
def run(old, new, reps=5000):
    torch.set_num_threads(4)
    folder = old.with_name(old.name+'-diag')
    index = json.loads((folder/'index.json').read_text())
    slots = torch.cat([torch.tensor(r['slots']).repeat_interleave(torch.tensor(r['length']))
                       for r in index['trials']])
    models = [load(p.with_suffix('.pt')) for p in (old,new)]
    ref, expanded = [d['summary'] for d in models]
    assert ref['sha']==expanded['sha'] and index['bank']==ref['banks'][2]
    assert ref['banks']==expanded['banks'][:len(ref['banks'])]
    x,y,t,m,_ = read(folder,ref['sha'])
    assert len(slots)==len(y) and int((t==0).sum())==20480
    scores=[]
    for d in models:
        net=Risk()
        net.load_state_dict(d['model'])
        scores.append(predict(net.eval(),x).softmax(1)[:,1])
    out=dict(bank=index['bank'], classifiers=[digest(p.with_suffix('.pt')) for p in (old,new)],
             reps=reps, times={})
    for step in (0,20,32,40,64):
        mask=t==step
        au=[auc(y[mask],s[mask]) for s in scores]
        if step in (0,20,40):
            key='start' if not step else 'step'+str(step)
            assert au==[d['summary']['diagnostic'][key]['auc'] for d in models]
        tasks={}
        draws=[]
        for i,(name,mesh) in enumerate(zip(TASKS,(6,14,13,8,19),strict=True)):
            k=mask & (m==mesh)
            assert int(k.sum())>0
            pair=np.stack([tail_draws(slots[k].numpy(),s[k].numpy(),y[k].numpy(),
                                      731+i,reps) for s in scores])
            tasks[name]=dict(n=int(k.sum()),fail=int(y[k].sum()),**compare_rates(*pair))
            draws.append(pair)
        out['times'][step]=dict(auc=au,tasks=tasks,macro=compare_rates(*np.mean(draws,axis=0)))
    return out


if __name__=='__main__':
    result=run(Path(sys.argv[1]),Path(sys.argv[2]))
    with Path(sys.argv[3]).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
