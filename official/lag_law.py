"""Overlap of two proposal laws and actual alignment under fixed-order cumulative sampling."""
import json
from pathlib import Path
import sys
import torch

from flat_source import TABLE as FLAT
from grow_source import PARENTS
from lag_build import PRIOR
from state_risk import digest,load
from target_training import fingerprint

ORDER=('reclose59','lagclose59','matchclose59')
PAIRS=((0,1),(1,2),(0,2))


def overlap(p,q):
    assert p.ndim==q.ndim==1 and len(p)==len(q)>1
    for v in (p,q):
        assert v.dtype==torch.float64 and (v>0).all() and abs(float(v.sum())-1)<1.e-12
    a,b=p.cumsum(0),q.cumsum(0)
    a[-1]=b[-1]=1.
    upper=torch.minimum(a,b)
    lower=torch.cat([a.new_zeros(1),torch.maximum(a,b)[:-1]])
    exact=float((upper-lower).clamp_min(0).sum())
    best=float(torch.minimum(p,q).sum())
    tv=.5*float((p-q).abs().sum())
    assert 0<=exact<=best+2.e-10 and abs(tv+best-1)<1.e-12
    return dict(tv=tv,overlap=best,cdf=exact)


def source(history):
    entry=PARENTS['growplain']
    base=history/'target20'/'search'/entry['job']
    packs=[]
    for s,stamp in zip((66,67),entry['records'],strict=True):
        path=base/f'control-{s}.pt'
        assert digest(path)==stamp
        r=load(path)
        assert r['seed']==s and r['mode']=='control' and r['ticks']==160000
        d=r['draw_summary']
        assert d['after']==[64000,128000] and len(d['versions'])==3
        _,a,b=d['versions']
        p=r['p']
        u=torch.full_like(p,1./len(p))
        task=r['slots']['cells'].long()%5
        ns=torch.bincount(task)
        assert len(p)==262144 and torch.equal(.2/ns[task].double(),p)
        assert fingerprint([p,u])==FLAT
        for z,w in [(a,PRIOR),(b,entry)]:
            assert fingerprint([p,z])==w['table'] and fingerprint([(p/z).float()])==w['ratio']
        packs.append([p,b,a,u,task])
        del r,d
    assert all(torch.equal(a,b) for a,b in zip(*packs,strict=True))
    p,*qs,task=packs[0]
    return p,qs,task


def run(history):
    p,qs,_=source(history)
    rows={}
    for i,j in PAIRS:
        rows[ORDER[i]+'_vs_'+ORDER[j]]=overlap(qs[i],qs[j])
    return dict(order=list(ORDER),records=PARENTS['growplain']['records'],
                laws={m:fingerprint([p,q]) for m,q in zip(ORDER,qs,strict=True)},pairs=rows)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
