"""Nested post-hoc budgets on recorded pre-action rankings. No test scenes and no retraining."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fork_head_report import check_panel,read,sha,PREFIX,PIN,CODE
from cycle_rule import REF,POP,MAX,TIMES
from cycle_analysis import HEAD,REPS,SEED


QUOTAS=tuple(range(4,MAX+1,4))


def subsets(panel):
    w=panel['origin'].double().numpy()
    p=panel['p'].double().numpy()
    rank=w*w*p*(1-p)
    live=panel['order'][2*REF:]
    eligible=live[panel['active'][live]].numpy()
    scores=[np.zeros_like(w),panel['score'].numpy(),rank,rank/np.maximum(8.,panel['estimate'].numpy())]
    assert np.isfinite(scores).all()
    return [eligible[np.argsort(-z[eligible],kind='stable')[:MAX]] for z in scores]


def amounts(panel,a):
    order=subsets(panel)
    ids=a[:,0].astype(np.int64)
    assert (np.diff(ids)>0).all()
    assert np.array_equal(ids,np.unique(np.concatenate(order)))
    duration=a[:,4:6].mean(1)
    gain=a[:,6]
    out=np.empty((4,len(QUOTAS),3))
    for j,s in enumerate(order):
        pick=np.searchsorted(ids,s)
        assert np.array_equal(np.sort(pick),np.flatnonzero(a[:,8+j]))
        for k,q in enumerate(QUOTAS):
            z=pick[:q]
            out[j,k]=[len(z),duration[z].sum(),gain[z].sum()]
    return out


def read_groups(jobs,centers,source):
    assert sha(centers)==PIN
    tables=torch.load(centers,weights_only=True,map_location='cpu')['tables']
    record=json.loads(source.read_bytes())
    assert record['source']==CODE and record['batches']==64 and not record['pilot']
    raw=iter(record['raw'])
    result=[]
    for i in range(4000,4064):
        folder=jobs/('FzJudge'+('First' if i<4032 else 'Second')+'fz10')
        assert sha(folder/'freeze.sha')==CODE
        root=folder/PREFIX
        both=[]
        for j in (0,1):
            r,h=read(root,i,j,'judge')
            f=root/f'fit-{i}-{j}.pt'
            assert next(raw)==dict(index=i,rank=j,sha=h,file=sha(f),random=r['random'])
            info=torch.load(f,weights_only=True,map_location='cpu')
            x,a=check_panel(r,info,tables,False)
            z=amounts(info['panel'],a)
            assert (z[:,-1,0]==min(24,r['eligible'])).all()
            np.testing.assert_allclose(z[:,-1,1:]/POP,x[2:].reshape(2,4).T,rtol=1.e-12,atol=1.e-12)
            both.append(np.r_[x[:2],z.ravel()/POP])
        result.append(np.mean(both,axis=0))
    assert next(raw,None) is None
    rows=np.asarray(result).reshape(16,4,-1).transpose(1,0,2)
    return rows,record['statistics']


def metrics(row):
    """C,V per initial draw, then counts, duration and gains per initial draw."""
    c=row[...,0,None,None]
    v=row[...,1,None,None]
    assert np.isfinite(row).all() and (c>0).all() and (v>0).all()
    q,d,g=np.moveaxis(row[...,2:].reshape((*row.shape[:-1],4,6,3)),-1,0)
    dd=np.diff(d,axis=-1,prepend=0.)
    dg=np.diff(g,axis=-1,prepend=0.)
    assert (dd>=0).all() and (np.diff(q,axis=-1,prepend=0.)>=0).all()
    net=(c+d)*(v-g)/(c*v)-1.
    diff=np.diff(net,axis=-1,prepend=0.)
    # Exact finite difference, including the cost/gain product within this tranche.
    np.testing.assert_allclose(diff,(dd*(v-g+dg)-(c+d)*dg)/(c*v),rtol=1.e-9,atol=2.e-15)
    return np.stack((net,diff),-1),q,d,g,dd,dg,(v-g+dg)/(c+d)


def analyze(x,stats,reps=REPS):
    assert x.shape==(4,16,74)
    avg=x.mean((0,1))
    points,q,d,g,dd,dg,limit=metrics(avg)
    for j,k in enumerate(HEAD):
        z=stats['comparisons']['all'][k]
        np.testing.assert_allclose(points[j,-1,0],z['net'],rtol=0,atol=2.e-14)
    rng=np.random.default_rng(SEED)
    pooled=[]
    for lo in range(0,reps,200):
        ix=rng.integers(0,16,size=(min(reps-lo,200),4,16))
        pooled.append(x[np.arange(4)[None,:,None],ix].mean((1,2)))
    b=metrics(np.vstack(pooled))[0]
    sd=b.std(0,ddof=1)
    assert (sd>0).all()
    critical=np.quantile((np.abs(b-points)/sd).max((1,2,3)),.95)
    out={}
    for j,k in enumerate(HEAD):
        rows=out[k]=[]
        for h,num in enumerate(QUOTAS):
            extra=dd[j,h]
            assert extra>0
            r=dict(quota=num,copies=int(np.rint(q[j,h]*x.shape[0]*x.shape[1]*2*POP)),
                   cost=d[j,h],gain=g[j,h],extra_cost=extra,extra_gain=dg[j,h],
                   break_even=limit[j,h],actual=dg[j,h]/extra)
            for l,field in enumerate(('cumulative','increment')):
                z=points[j,h,l]
                e=critical*sd[j,h,l]
                r[field]=dict(net=z,joint=[z-e,z+e])
            assert (r['increment']['net']<0)==(r['actual']>r['break_even'])
            rows.append(r)
    return dict(reps=reps,seed=SEED,critical=critical,comparisons=points.size,groups=out,
                original_steps=avg[0],original_variance=avg[1])


if __name__=='__main__':
    torch.set_num_threads(2)
    x,stats=read_groups(*map(Path,sys.argv[1:]))
    z=analyze(x,stats)
    z['digest']=sha(Path(sys.argv[-1]))
    print(json.dumps(z,indent=1,sort_keys=True,allow_nan=False))
