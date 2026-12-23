"""Count failed starts, weighted failure concentration and failed slots in the first thousand updates."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from fixed_five import TASKS
from pool_catalog import SEEDS,WIDTH
from pool_evidence import inputs,starts,births
from pool_publish import lookup,BANK,OFFICIAL,ARMS
from state_risk import load,digest

TICKS=32000
STEPS=2*WIDTH*TICKS


def worker(root,name,stem,seed,ref):
    tasks,_,p,q=ref
    path=root/'transport50'/'review'/'births63v1'/stem/f'first-block-{seed}.pt'
    d=load(path)
    assert d['seed']==seed and d['ticks']==TICKS and d['bank']==BANK
    val=d['draws']
    if name.startswith('flow'):
        assert val['after']==val['reset_offset']==[] and np.array_equal(val['versions'].numpy(),q[None])
    at,ix,u=starts(val,seed,TICKS,tasks,p,q)
    x=d['failures'].numpy()
    assert x.shape[1]==7 and x.dtype==np.float64 and np.isfinite(x).all()
    end,who,slot,safe=exact=x[:,:4].astype(np.int64).T
    assert np.array_equal(exact.T,x[:,:4]) and np.isin(safe,[0,1]).all()
    assert (np.diff(end)>0).all() and end.max()<TICKS*WIDTH and who.min()>=0
    delta=end//WIDTH-who//WIDTH
    assert delta.min()>=0 and delta.max()<=349 and (delta[safe==0]==349).all()
    births(at,ix,who,slot)
    assert np.isin(end+WIDTH,at,assume_unique=True).all()
    tree=name.endswith('tree')
    ratios=np.array([.25,.5,1.,4/3] if tree else [1.],np.float32)
    base=(p[slot]/q[slot]).astype(np.float32)
    w=x[:,4]
    matches=base[:,None]*ratios[None,:]==w[:,None]
    assert (matches.sum(1)==1).all()
    coeff=ratios[matches.argmax(1)]
    _,inv,count=np.unique(who,return_inverse=True,return_counts=True)
    assert count.max()<=(4 if tree else 1)
    assert np.bincount(inv,weights=coeff).max()<=4/3+1.e-7
    if not tree:
        assert np.all(end%WIDTH==who%WIDTH)
    order=at.argsort()
    where=order[np.searchsorted(at[order],who)]
    assert np.array_equal(ix[where],slot)
    valid=int(np.searchsorted(at//WIDTH,TICKS-350,side='right'))
    assert np.array_equal(who//WIDTH<=TICKS-350,where<valid)
    row=dict(seed=seed,sha=digest(path),total=len(ix),eligible=valid,failures=len(x))
    return dict(row=row,slots=ix,u=u,where=where,slot=slot,safety=safe,weight=w)


def count(rows,tasks,limits):
    roots=[]
    slots=[]
    safety=[]
    weight=[]
    for j,(r,n) in enumerate(zip(rows,limits,strict=True)):
        assert n<=len(r['slots'])
        use=r['where']<n
        roots.append(2*r['where'][use]+j)
        slots.append(r['slot'][use])
        safety.append(r['safety'][use])
        weight.append(r['weight'][use])
    root,slot,safe,w=map(np.concatenate,(roots,slots,safety,weight))
    _,first,inv,size=np.unique(root,return_index=True,return_inverse=True,return_counts=True)
    assert np.array_equal(slot[first][inv],slot)
    def freq(v):
        return np.bincount(tasks[v],minlength=5).tolist()
    K=np.unique(slot)
    per_root=np.bincount(inv,weights=w)
    eff=lambda z:float(z.sum()**2/(z@z))
    return dict(starts=int(sum(limits)),paths=len(root),safety=int(safe.sum()),timeout=int(len(root)-safe.sum()),
                roots=len(size),extra=len(root)-len(size),slots=len(K),by_slot=freq(K),
                by_root=freq(slot[first]),by_path=freq(slot),by_safety=freq(slot[safe==1]),
                multiplicity=np.bincount(size,minlength=5)[1:].tolist(),
                mass=float(w.sum()),path_ess=eff(w),root_ess=eff(per_root))


def run(root):
    ref=inputs(root)
    tasks=ref[0]
    data={}
    first=None
    for name in ARMS:
        model,proof=lookup(root,name,55000)
        assert proof['parent']==OFFICIAL and not proof['refresh'] and proof['ticks']==TICKS
        rows=[worker(root,name,proof['stem'],s,ref) for s in SEEDS]
        if first is None:
            first=rows
        for a,b in zip(first,rows,strict=True):
            n=min(len(a['u']),len(b['u']))
            assert all(np.array_equal(a[k][:n],b[k][:n]) for k in ('u','slots'))
        full=count(rows,tasks,[r['row']['total'] for r in rows])
        steps,done,good,unsafe,_=np.array(proof['training']).T
        assert np.array_equal(done-good,full['by_path']) and np.array_equal(unsafe,full['by_safety'])
        assert done.sum()+WIDTH*2==full['starts'] and steps.sum()==STEPS
        full.update(per_10k={k:full[k]*10000/STEPS for k in ('paths','roots','slots','path_ess','root_ess')})
        complete=count(rows,tasks,[r['row']['eligible'] for r in rows])
        if name.endswith('plain'):
            control=rows
        else:
            bounds=[min(a['row']['eligible'],b['row']['eligible']) for a,b in zip(control,rows,strict=True)]
            for a,b,n in zip(control,rows,bounds,strict=True):
                assert all(np.array_equal(a[k][:n],b[k][:n]) for k in ('u','slots'))
            data[name.replace('tree','plain')]['matched']=count(control,tasks,bounds)
        data[name]=dict(model=digest(model),log=proof['log'],records=[r['row'] for r in rows],
                        full=full,complete=complete)
        if name.endswith('tree'):
            data[name]['matched']=count(rows,tasks,bounds)
    return dict(parent=OFFICIAL,tasks=list(TASKS),ticks=TICKS,steps=STEPS,bank=BANK,
                last_included_birth=TICKS-350,arms=data)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
