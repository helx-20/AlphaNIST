"""Fixed-trajectory replay of PPO coefficients, including every rank-local normalizer.

The conditional mean below traces the reach of observed failures inside an
update. It is neither GAE nor an estimate of the gradient or policy value.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from grow_family import UNITS,NAMES
from grow_future import audit
from grow_novel import rows_for
from pool_catalog import WIDTH
from pool_evidence import inputs
from state_risk import digest,load

FACTORS=(np.asarray(UNITS)/12.).astype(np.float32)
RELAXED=FACTORS.copy()
RELAXED[:2]=np.sqrt(RELAXED[:2])
SCOPES=('all','failed_terminal','failure_reach','any_failed_descendant')
COLUMNS=('count','baseline','relaxed')


def redirect(unit,live,moves):
    """Apply disjoint copies and retain the record of displaced low-risk paths."""
    src,dst=moves[:,:2].T
    group=moves[:,1:5]
    assert (moves>=0).all() and (moves<len(live)).all()
    assert len(np.unique(group))==group.size and not np.isin(src,group).any()
    assert (unit[group]==2).all()
    distinct,fan=np.unique(src,return_counts=True)
    assert np.isin(fan,[1,3]).all() and np.isin(unit[distinct],[1,2]).all()
    assert (unit[distinct[fan==3]]==2).all()
    unit[distinct]-=(1+(fan==3).astype(np.int8))
    unit[dst]=unit[src]
    unit[group[:,1:]]=3
    live[dst]=live[src]
    return src,dst,distinct,fan+1


def reach(done,failed,edges):
    """Sum over descendants with reciprocal fan weights, stopping at reset or rollout edge."""
    n,width=done.shape
    assert failed.shape==done.shape and not np.any(failed&~done)
    r=np.zeros_like(done,dtype=np.float32)
    v=np.zeros(width,dtype=np.float32)
    for t in range(n-1,-1,-1):
        v[done[t]]=0
        v[failed[t]]=1
        r[t]=v
        if t in edges and t>0:
            src,dst,first,fan=edges[t]
            assert not np.any(done[t-1,first]) and not np.any(done[t-1,dst])
            np.add.at(v,src,v[dst])
            v[first]/=fan
            v[dst]=0
    assert np.all((r>=0)&(r<=1))
    return r


def normalize(w):
    assert w.dtype==np.float32 and np.all(w>0)
    q=w.astype(np.float64)
    return (q*(q.size/q.sum())).astype(np.float32)


def block(tasks,units,base,done,failed,edges):
    r=reach(done,failed,edges)
    key=tasks.astype(np.int64)*4+units
    assert key.min()>=0 and key.max()<20
    raw=base*FACTORS[units]
    other=base*RELAXED[units]
    w0,w1=map(normalize,(raw,other))
    z=np.zeros((len(SCOPES),len(COLUMNS),5,4))
    def hist(ix,v):
        return np.bincount(ix,weights=v,minlength=20).reshape(5,4)
    z[0,0]=hist(key.ravel(),None)
    z[0,1]=hist(key.ravel(),w0.ravel())
    z[0,2]=hist(key.ravel(),w1.ravel())
    bad=key[failed]
    z[1,0]=hist(bad,None)
    z[1,1]=hist(bad,w0[failed])
    z[1,2]=hist(bad,w1[failed])
    any_fail=r>0
    tail=key[any_fail]
    v=r[any_fail].astype(np.float64)
    z[2,0]=hist(tail,v)
    z[3,0]=hist(tail,None)
    for j,w in enumerate((w0,w1),1):
        z[2,j]=hist(tail,w[any_fail]*v)
        z[3,j]=hist(tail,w[any_fail])
    return z,raw,w0,w1


def worker(root,d,report,row,tasks,p):
    seed=report['seed']
    folder=root/'target20'/'search'/d['stem']
    a=folder/f"{d['arm']}-{seed}.pt"
    b=folder/f'pool-{seed}.pt'
    assert digest(a)==report['record'] and digest(b)==report['tape']
    draws=load(a)['draw_summary']
    tape=load(b)
    assert tape['seed']==seed and tape['bank']==d['bank']
    trace=tape['trace'].numpy()
    stop=d['ticks']
    assert trace.shape==(stop,6) and stop==32*d['updates']
    moves=np.empty((0,6),dtype=np.int64)
    if d['arm']=='tree':
        assert tape['fields']==['tick','source','dest','keep1','keep2','keep3','draw']
        orig=tape['moves'][:,:6].numpy()
        moves=orig.astype(np.int64)
        assert np.array_equal(moves,orig) and len(moves)==report['branches']['copies']
        assert (np.diff(moves[:,0])>=0).all() and not (moves[:,0]%8).any()
        assert moves[0,0]>0 and moves[-1,0]<stop
        del orig
    del tape
    table=(p[None,:]/draws['versions'].numpy()).astype(np.float32)
    at=row['at']
    labels=row['slots']
    scale=table[np.searchsorted(draws['after'],row['when'],'left'),labels]
    del draws
    ticks=np.arange(stop+2)
    cut=np.searchsorted(row['when'],ticks)
    copy=np.searchsorted(moves[:,0],ticks)
    fail=np.searchsorted(row['terminal'],ticks)
    lane=at%WIDTH
    live=np.full(WIDTH,-1,dtype=np.int64)
    unit=np.full(WIDTH,-1,dtype=np.int8)
    lanes=np.arange(1,WIDTH+1,dtype=np.int64)
    old=np.empty((32,WIDTH),np.int64)
    levels=np.empty_like(old,np.int8)
    done=np.empty_like(old,bool)
    failed=np.empty_like(old,bool)
    totals=np.zeros((2,len(SCOPES),len(COLUMNS),5,4))
    ess=np.zeros((2,2))
    for start in range(0,stop,32):
        done.fill(False)
        failed.fill(False)
        edges={}
        for j in range(32):
            t=start+j
            lo,hi,next_=cut[t:t+3]
            changed=lane[lo:hi]
            live[changed]=np.arange(lo,hi)
            unit[changed]=2
            if copy[t]<copy[t+1]:
                edges[j]=redirect(unit,live,moves[copy[t]:copy[t+1],1:])
            done[j,lane[hi:next_]]=True
            old[j]=live
            levels[j]=unit
        section=slice(start,start+32)
        ix=slice(fail[start],fail[start+32])
        pos=row['finish'][ix]-start*WIDTH
        failed.ravel()[pos]=True
        assert (old>=0).all() and np.array_equal(old.ravel()[pos],row['where'][ix])
        slot=labels[old]
        origin=at[old]
        age=ticks[section,None]-origin//WIDTH
        assert age.min()>=0 and age.max()<=349
        hashes=np.stack((slot@lanes,origin@lanes,np.asarray(UNITS)[levels]@lanes,age@lanes),axis=1)
        assert np.array_equal(trace[section,:4],hashes)
        z,raw,w0,w1=block(tasks[slot],levels,scale[old],done,failed,edges)
        q=raw.astype(np.float64)
        np.testing.assert_allclose(trace[section,4:],np.stack((q.sum(1),(q*q).sum(1)),1),rtol=1.e-11,atol=1.e-10)
        assert np.array_equal(raw.ravel()[pos],row['weight'][ix])
        assert np.array_equal(w0.ravel()[pos],row['normalized'][ix])
        group=int(start>=d['entropy_on']*32)
        totals[group]+=z
        ess[group]+=[np.square(w,dtype=np.float64).sum() for w in (w0,w1)]
    np.testing.assert_allclose(totals[:,0].sum((2,3)),np.array([d['entropy_on'],d['entropy_off']])[:,None]*np.full((1,3),32*WIDTH),rtol=1.e-7)
    assert np.all(totals[:,1]<=totals[:,2]) and np.all(totals[:,2]<=totals[:,3])
    np.testing.assert_allclose(totals[:,1,1].sum(),row['normalized'].sum(),rtol=1.e-10)
    if d['arm']=='control':
        assert np.array_equal(totals[:,:,1],totals[:,:,2])
    return totals,ess


def run(root,n,i):
    tasks,_,p,_=inputs(root)
    assert i in (0,1)
    name=NAMES[i]
    d,stamp=audit(name,n)
    rows=rows_for(root,d,p,[68,69])
    a,b=[worker(root,d,r,row,tasks,p) for r,row in zip(d['ranks'],rows,strict=True)]
    z=a[0]+b[0]
    assert np.array_equal(z[:,1,0].sum((0,2)),np.asarray(d['total']['by_task'])[:,2])
    assert np.array_equal(z[:,0,0].sum((0,2)),np.asarray(d['total']['by_task'])[:,0])
    return dict(method=name,steps=d['total']['steps'],updates=n,source=stamp,tasks=list(TASKS),
                multiplier_twelfths=list(UNITS),relaxed=RELAXED.tolist(),columns=list(COLUMNS),
                rows=list(SCOPES),entropy=['on','off'],stats=z.tolist(),squares=(a[1]+b[1]).tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),
                     allow_nan=False,separators=(',',':')))
