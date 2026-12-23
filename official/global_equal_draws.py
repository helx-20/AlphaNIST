"""Match on per-rank reset draws only while the two catalog CDFs are identical."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from global_cohorts import SEEDS,inspect
from global_sources import count
from fixed_five import TASKS
from pool_evidence import inputs
from state_risk import load,digest

PAIRS={'pooltree':('poolplain',5000),'flowtree':('flowplain',2000),
       'histtree':('histplain',100),'histlight':('histplain',100)}


def bounds(plain,split,stop):
    limits=[]
    for a,b in zip(plain,split,strict=True):
        for r in (a,b):
            assert stop<=r['same_until'] and stop>=350
            assert np.all(r['terminal'][r['birth']<=stop-350]<stop)
        n=min(int(np.searchsorted(r['when'],stop-350,'right')) for r in (a,b))
        assert n>0
        for field in ['uniforms','slots']:
            assert np.array_equal(a[field][:n],b[field][:n])
        limits.append(n)
    return limits


def trace(folder,m,ref,initial):
    task,_,p,q=ref
    tag=f'Search{m.capitalize()}S66U5000'
    path=folder/(tag+'.json')
    r=json.loads(path.read_bytes())
    assert r['stem']==tag
    assert r['log']==digest(folder/(tag+'.log')) and r['updates']==5000 and r['solver_faults']==0
    arm=r['arm']
    assert arm==('control' if m.endswith('plain') else 'tree')
    data=[]
    for seed,proof in zip(SEEDS,r['ranks'],strict=True):
        row=inspect(folder,tag,arm,seed,proof,p,q,160000,False)
        draws=load(folder/'target20'/'search'/tag/f'{arm}-{seed}.pt')['draw_summary']
        edges=draws.get('after',[])
        assert (edges[0] if len(edges) else 160000)==initial*32
        row['uniforms']=draws['uniforms'].numpy()
        row['same_until']=32*initial
        assert row['uniforms'].shape==row['slots'].shape
        assert draws['seed']==seed+760000
        data.append(row)
    return data,digest(path)


def run(folder,m):
    other,initial=PAIRS[m]
    ref=inputs(folder)
    tasks=ref[0]
    a,ha=trace(folder,other,ref,initial)
    b,hb=trace(folder,m,ref,initial)
    snapshots=[]
    for n in ([100] if initial==100 else range(1000,initial+1,1000)):
        stop=n*32
        limits=bounds(a,b,stop)
        def metrics(rows):
            complete=[int(np.searchsorted(r['when'],stop-350,'right')) for r in rows]
            equal=count(rows,tasks,limits)
            actual=count(rows,tasks,complete)
            assert all(equal[key]<=actual[key] for key in ('paths','starts','roots','slots'))
            return dict(actual=actual,equal=equal,last_birth=[int(r['when'][i-1]) for r,i in zip(rows,limits,strict=True)])
        plain=metrics(a)
        split=metrics(b)
        assert plain['equal']['starts']==split['equal']['starts']==sum(limits)
        snapshots.append(dict(updates=n,last_eligible=stop-350,limits=limits,control=plain,tree=split))
    return dict(method=m,control=other,training=[ha,hb],tasks=list(TASKS),initial=initial,series=snapshots)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))
