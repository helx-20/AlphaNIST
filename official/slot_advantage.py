"""Replay a proposal based on trailing raw advantage per action, without training."""
import numpy as np
import torch

from online_starts import SPAN,CAP,HALF,MIX,PSEUDO
from target_reset import probabilities


HORIZON=32


def episode_sums(data,rows,block=64):
    """Group every action on its issuing slot and episode, including cross-batch paths."""
    updates,fields,h,n=data.shape
    assert h==HORIZON and fields==3 and data.dtype==torch.float32
    ticks=updates*h
    end,lane,_,length,_,bits,_=rows.T
    assert ((lane>=0)&(lane<n)&(length>=0)&(end>=length)&(end<=ticks)).all()
    ix=np.flatnonzero(length>0)
    order=ix[np.argsort(lane[ix],kind='stable')]
    starts=lane[order].astype(np.int64)*ticks+end[order]-length[order]
    assert np.array_equal(starts+length[order],np.r_[starts[1:],n*ticks])
    assert starts[0]==0 and len(order)>0
    mass=data[:,2].numpy().sum(axis=(1,2),dtype=np.float64)
    assert (mass>0).all()
    factor=(n*h/mass)[None,:,None]
    out=np.zeros((len(rows),4),dtype=np.float64)
    for j in range(0,n,block):
        stop=min(j+block,n)
        lo,hi=np.searchsorted(starts,[j*ticks,stop*ticks])
        idx=order[lo:hi]
        assert (lane[idx]>=j).all() and (lane[idx]<stop).all()
        w=data[:,2,:,j:stop].numpy().transpose(2,0,1)
        assert np.array_equal(w.ravel(),np.repeat(bits[idx].view(np.float32),length[idx]))
        v=(w*factor).astype(np.float32).astype(np.float64).ravel()**2
        first=starts[lo:hi]-j*ticks
        for c in (0,1):
            z=data[:,c,:,j:stop].numpy().transpose(2,0,1).ravel().astype(np.float64)**2
            out[idx,c]=np.add.reduceat(z,first)
            out[idx,c+2]=np.add.reduceat(z*v,first)
    assert np.isfinite(out).all() and (out>=0).all()
    return out


def ready(j):
    """First new reset after GAE for every start from cohort j-1 is available."""
    assert j>0 and SPAN%HORIZON==0
    final_end=j*SPAN-1+CAP
    return ((final_end+HORIZON-1)//HORIZON)*HORIZON+1


def scores(cells,history):
    """Smooth within task by the equivalent of 32 typical episodes."""
    task=cells.long().numpy()%5
    assert history.shape==(len(task),4) and (history>=0).all()
    cost,n,bad,ss=history.T
    assert (bad<=n).all() and (n<=cost).all()
    totals=np.stack([np.bincount(task,weights=x,minlength=5) for x in history.T],1)
    steps,visits,fails,sq=totals[task].T
    base=(steps+640.)/(visits+10.)
    per_step=np.divide(sq,steps,out=np.zeros_like(steps),where=steps>0)
    rate=(bad+PSEUDO*(fails+1.)/(visits+100.))/(n+PSEUDO)
    rms=np.sqrt((ss+PSEUDO*base*per_step)/(cost+PSEUDO*base))
    # A task without any squared advantage receives its uniform law.
    weight=np.where(sq>0,rms,1.)
    p,q=probabilities(cells,torch.from_numpy(weight),mix=MIX)
    # Use the exact unmodified law for tasks without evidence. Mixing identical
    # laws computed in a different arithmetic order can change the final bit.
    return np.where(sq>0,q.numpy(),p.numpy()),rms,rate


def replay(cells,rows,energy,ticks):
    """All decisions use only whole cohorts. Never condition the law on future data."""
    end,_,slot,length,result,_,_=rows.T
    start=end-length
    assert len(energy)==len(end) and energy.ndim==1
    k=len(cells)
    history=np.zeros((k,4))
    boundaries=[0]
    items=[scores(cells,history)]
    j=1
    while ready(j)<=ticks:
        mask=(start>=(j-1)*SPAN)&(start<j*SPAN)
        assert mask.any() and (result[mask]>0).all() and (end[mask]<ready(j)).all()
        part=[np.bincount(slot[mask],weights=v[mask],minlength=k)
              for v in (length,result>0,result>=2,energy)]
        history*=2.**(-SPAN/HALF)
        history+=np.stack(part,1)
        boundaries.append(ready(j))
        items.append(scores(cells,history))
        j+=1
    return np.array(boundaries),*[np.stack(x) for x in zip(*items,strict=True)]


def second(length,sums,ratio,w):
    """Integrated squared coefficient at a common cost, before and after mean scaling."""
    assert sums.shape==(len(length),2) and (length>0).all() and (w>0).all() and (ratio>0).all()
    cost=ratio@length
    mean=(ratio*w)@length/cost
    v=(ratio*w**2)@sums/cost
    # First two columns use p/q directly. Last two normalize within this stratum.
    return np.r_[v,v/mean**2]


def compare(x,energy,observed,alt,ticks):
    """Score on the observed trajectory. Split at every change of either proposal."""
    end,_,slot,length,result,bits,_=x.T
    start=end-length
    b,q=observed
    a,r=alt
    p=q[0]
    np.testing.assert_array_equal(p,r[0])
    closed=start<=ticks-CAP
    assert (result[closed]>0).all()
    cut=np.union1d(b,a)
    cut=np.r_[cut[cut<=ticks-CAP],ticks-CAP+1]
    sums=np.zeros((3,4))
    actual=np.zeros(2)
    strata=[]
    for l,h in zip(cut[:-1],cut[1:],strict=True):
        take=(start>=l)&(start<h)
        if not take.any():
            continue
        k=slot[take]
        issue=q[np.searchsorted(b,l,side='right')-1,k]
        target=p[k]
        candidate=r[np.searchsorted(a,l,side='right')-1,k]
        assert np.array_equal((target/issue).astype(np.float32),bits[take].view(np.float32))
        cost=length[take]
        y=energy[take,:2]
        m=np.stack([second(cost,y,v/issue,target/v) for v in (target,issue,candidate)])
        budget=int(cost.sum())
        sums+=m*budget
        actual+=energy[take,2:].sum(0)
        strata.append(dict(first=int(l),last=int(h-1),actions=budget,episodes=len(k)))
    assert sum(s['actions'] for s in strata)==length[closed].sum()
    assert sum(s['episodes'] for s in strata)==closed.sum()
    np.testing.assert_allclose(actual,energy[closed,2:].sum(0),rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(sums[0,:2],sums[0,2:],rtol=1.e-13,atol=1.e-12)
    return sums,actual,strata
