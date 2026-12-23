"""Counterfactual centering and scaling on the exact PPO rollout, before clipping."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import torch

from advantage_trace import FIELDS
from risk_coverage import FIELDS as COVERAGE
from search_trial import Trial,SCORED,ONLINE
from state_risk import digest, load


def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def compare(data,*,max_weight=2.):
    """Rows are worker updates. Columns after flattening are actions in tick/lane order."""
    assert data.ndim==4 and data.shape[1]==3 and data.dtype==torch.float32
    assert torch.isfinite(data).all()
    raw,applied,w=data.flatten(2).double().unbind(1)
    n=w.shape[1]
    assert n>1 and (w>0).all() and (w<=float(np.float32(max_weight))).all()
    # The loss casts the per-rollout normalized coefficient to float32.
    norm=w*(n/w.sum(1,keepdim=True))
    coef=norm.float().double()
    mass=coef.sum(1,keepdim=True)
    assert (mass-n).abs().max()<n*1.e-7

    def center(x,v):
        m=(x*v).sum(1,keepdim=True)/v.sum(1,keepdim=True)
        sd=(((x-m).square()*v).sum(1,keepdim=True)/v.sum(1,keepdim=True)*(n/(n-1))).sqrt()
        return (x-m)/(sd+1.e-8),m,sd

    a,m,s=center(raw,torch.ones_like(raw))
    torch.testing.assert_close(a,applied,rtol=3.e-5,atol=1.e-5)
    b,v,t=center(raw,coef)
    # Compare the two reductions in the same precision to remove rounding artifacts.
    changed=((a<0)&(b>0))|((a>0)&(b<0))
    zeros=(a==0)|(b==0)
    assert not (zeros&changed).any()
    def frac(x):
        return (x*coef).sum(1,keepdim=True)/mass
    measures=dict(raw_mean=m,raw_sd=s,weighted_mean=v,weighted_sd=t,
                  shift=(v-m)/(s+1.e-8),absolute_shift=((v-m)/(s+1.e-8)).abs(),
                  sd_ratio=(t+1.e-8)/(s+1.e-8),cross=changed.double().mean(1,keepdim=True),
                  cross_weight=frac(changed),zero=zeros.double().mean(1,keepdim=True),
                  zero_weight=frac(zeros),weighted_mse=frac((b-a).square()),
                  cross_abs_before=frac(a.abs()*changed),all_abs_before=frac(a.abs()),
                  abs_error=(a-applied).abs().amax(1,keepdim=True))
    return {k:z.flatten().numpy() for k,z in measures.items()},norm


def check(data,rows,block=8,*,max_weight=2.):
    """Reconcile physical terminal indices with the independent PPO coverage audit."""
    assert data.ndim==4 and rows.ndim==2 and rows.shape[1]==len(COVERAGE)
    n=data.shape[2]*data.shape[3]
    idx=rows[:,0].long()
    assert torch.equal(idx.double(),rows[:,0]) and (idx.diff()>0).all()
    assert (idx>=0).all() and (idx<len(data)*n).all()
    assert torch.equal(rows[:,4],data[:,2].reshape(-1)[idx].double())
    values=[]
    for i in range(0,len(data),block):
        out,norm=compare(data[i:i+block],max_weight=max_weight)
        select=(idx>=i*n)&(idx<(i+len(norm))*n)
        torch.testing.assert_close(norm.flatten()[idx[select]-i*n],rows[select,5],rtol=1.e-10,atol=1.e-12)
        values.append(out)
    return {k:np.concatenate([r[k] for r in values]) for k in values[0]}


def summarize(records):
    n=len(records['cross'])
    assert n and all(len(p)==n and np.isfinite(p).all() for p in records.values())
    z={k:float(v.mean()) for k,v in records.items()}
    z.update(worker_updates=n,max_abs_error=float(records['abs_error'].max()),
             weighted_rms=z['weighted_mse']**.5,
             abs_fraction_cross=(z['cross_abs_before']/z['all_abs_before'] if z['all_abs_before'] else None))
    for k in ('shift','absolute_shift','sd_ratio','cross','cross_weight'):
        z[k+'_p05_p50_p95']=np.quantile(records[k],[.05,.5,.95]).tolist()
    return z


def run(root,trial,proof):
    report=json.loads(proof.read_text())
    folder=trial.folder(root)
    log=Path(trial.stem+'.log')
    assert report['name']==trial.name and trial.name in (*ONLINE,*SCORED)
    assert report['stem']==trial.stem and report['log']==digest(log)
    assert report['updates']==trial.updates and report['solver_faults']==0
    assert report['total']['steps']==2*32*4096*trial.updates
    stamps=sorted(x for x in log.read_text().splitlines() if x.startswith('ADVANTAGE_TRACE '))
    assert stamps==[f'ADVANTAGE_TRACE {trial.stem} {seed} {trial.updates*32}' for seed in trial.seeds]
    joined=[]
    sources=[]
    for seed,r in zip(trial.seeds,report['ranks'],strict=True):
        path=folder/f'advantages-{seed}.pt'
        cover=folder/f'coverage-{trial.arm}-{seed}.pt'
        assert digest(cover)==r['coverage'] and r['seed']==seed
        c=load(cover)
        assert c['fields']==list(COVERAGE) and c['loss'] and c['n']==4096 and c['ticks']==trial.updates*32
        a=load(path)
        assert a['name']==trial.stem and a['fields']==list(FIELDS) and a['seed']==seed
        assert a['data'].shape==(trial.updates,3,32,4096)
        from online_starts import options
        from blend_starts import fp_bound as upper,BLENDS
        bound=(upper(trial.name) if trial.name in BLENDS else
               1./(1.-options(trial.name)[0]) if trial.name in ONLINE else 2.)
        z=check(a['data'],c['rows'],max_weight=bound)
        if trial.name in BLENDS:
            from blend_report import verify_steps
            target=folder/f'tree-{seed}.pt'
            side=folder/f'tree-{trial.updates}-{seed-trial.first}.pt'
            assert digest(target)==r['record'] and digest(side)==r['split']
            checked=verify_steps(load(target),load(side),a['data'],4096,trial.name)
        joined.append(z)
        sources.append(dict(seed=seed,trace=sha_file(path),coverage=r['coverage'],
                            terminals=len(c['rows']),summary=summarize(z)))
        if trial.name in BLENDS:
            sources[-1]['combined']=checked
        del a
    assert sum(s['terminals'] for s in sources)==report['total']['failed']
    def merge(i,j):
        return summarize({k:np.concatenate([s[k][i:j] for s in joined]) for k in joined[0]})
    windows=[dict(first=i+1,last=min(i+200,trial.updates),stats=merge(i,i+200))
             for i in range(0,trial.updates,200)]
    return dict(name=trial.stem,proof=digest(proof),model=report['model']['sha'],sources=sources,
                summary=merge(0,trial.updates),windows=windows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('method',choices=[*ONLINE,*SCORED])
    parser.add_argument('first',type=int)
    parser.add_argument('updates',type=int)
    args=parser.parse_args()
    trial=Trial(args.method,args.first,args.updates)
    torch.set_num_threads(2)
    print(json.dumps(run(args.root,trial,Path(trial.stem+'.json')),allow_nan=False,indent=2))
