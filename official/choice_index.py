"""Single-offer comparisons in mature natural-replay logs. Each archive write is a new identity."""
import numpy as np
from return_predict import ends

GROUP=['none','one','successes','mixed','failures']
KINDS=['success','early','later','timeout']
MEASURES=['offers','success','early','later','timeout','steps','success_steps','early_steps','later_steps','timeout_steps']
PROBS={'baseline':[4,4,4,4,4],'both':[4,4,1,7,1],'failed':[4,4,4,7,1]}


def history(id_,t,toss,y,finish,size,ticks):
    """How many retries already closed before this tick? Finish includes the reset at its end."""
    assert id_.dtype==np.int64 and t.dtype==np.int64 and toss.dtype==bool
    assert len(y)==len(t)==len(toss)==len(id_)==len(finish)
    assert not (np.diff(t)<0).any() and np.all((id_>=0)&(id_<size))
    assert np.all((finish>t)&(finish<=ticks)) and np.isin(y,[0,1,2]).all()
    assert 0<=size*(ticks+1)<2**63
    code=id_*(ticks+1)
    close=code[toss]+finish[toss]
    idx=np.argsort(close,kind='stable')
    base=np.cumsum(np.bincount(id_[toss],minlength=size),dtype=np.int64)
    before=(base-np.bincount(id_[toss],minlength=size))[id_]
    stop=np.searchsorted(close[idx],code+t,side='left')
    n=stop-before
    losses=np.r_[np.int64(0),np.cumsum(y[toss][idx]>0)]
    f=losses[stop]-losses[before]
    assert np.all((0<=f)&(f<=n))
    g=np.select([n==0,n==1,f==0,f<n],[0,1,2,3],4).astype(np.int64)
    return n,f,g


def windows(reset,d,width,ticks):
    """All lanes at one draw and slot see identical eligibility; keep duplicate offers in lane order."""
    at=reset[:,0].astype(np.int64)
    end=ends(at,width)
    t=at//width
    last=ticks-350
    n=np.searchsorted(t,last,side='right')
    assert (end[:n]>t[:n]).all()
    offer=d['draw']+d['slot'][d['id']]*(ticks+1)
    valid=np.unique(offer)
    k=t[:n]+reset[:n,1].astype(np.int64)*(ticks+1)
    idx=np.flatnonzero(np.isin(k,valid,kind='sort'))
    assert np.array_equal(offer,k[idx])
    finish=end[idx]
    length=finish-t[idx]
    prior=np.where(d['coins'],d['prior'][d['id']],0)
    assert (length>0).all() and (length+prior<=350).all()
    return finish,length,int(n),int((end[:n]-t[:n]).sum())


def strata(d,finish,ticks):
    u,t,z,y=d['id'],d['draw'],d['coins'],d['y']
    n,f,g=history(u,t,z,y,finish,len(d['write']),ticks)
    first=np.zeros(len(t),bool)
    first[np.unique(u,return_index=True)[1]]=True
    assert not np.any(n[first])
    ready=np.flatnonzero(n>=2)
    first_ready=np.zeros(len(t),bool)
    first_ready[ready[np.unique(u[ready],return_index=True)[1]]]=True
    return g,dict(all=np.ones(len(t),bool),first=first,ready=first_ready)


def counts(d,finish,length,ticks):
    g,panels=strata(d,finish,ticks)
    slot,coin=d['id'],d['coins']
    v=d['y'].astype(int)
    code=np.where(v==0,0,np.where(v==2,3,np.where(length<=8,1,2)))
    index=(((d['task'][slot]*5+g)*2+coin.astype(int))*4+code)
    assert code.min(initial=0)>=0 and index.max(initial=0)<200
    out={}
    for mode,k in panels.items():
        def tally(w=None):
            r=np.bincount(index[k],weights=w,minlength=200)
            assert np.array_equal(r,r.astype(np.int64))
            return r.astype(np.int64).reshape((5,5,2,4))
        a=tally()
        b=tally(length[k])
        assert a.sum()==k.sum() and b.sum()==length[k].sum()
        out[mode]=np.concatenate((a.sum(-1,keepdims=True),a,b.sum(-1,keepdims=True),b),-1)
    return out


def compare(table,prob):
    """Numerators multiplied by eight, including centered outcomes. Denominator external."""
    x=np.asarray(table)
    assert x.ndim==4 and x.shape==(5,5,2,10) and np.issubdtype(x.dtype,np.integer)
    assert (x>=0).all()
    for i in (0,5):
        assert np.array_equal(x[...,i],x[...,i+1:i+5].sum(-1))
    assert np.all(x[...,6:]>=x[...,1:5]) and np.all(x[...,6:]<=350*x[...,1:5])
    p=np.asarray(prob,dtype=np.int64)
    assert p.shape==(5,) and (p>=0).all() and (p<=8).all()
    rhs=x[:,:,1]-x[:,:,0]
    count=rhs[:,:,0].copy()
    rhs[:,:,5]-=64*count
    rhs[:,:,6]-=64*count
    rhs[:,:,1]-=count
    rhs[:,:,0]=0
    assert np.array_equal(rhs[:,:,6:].sum(-1),rhs[:,:,5])
    assert not np.any(rhs[:,:,1:5].sum(-1))
    opportunity=x.sum(2)[:,:,0]
    return dict(delta8=(2*(p-4)[None,:,None]*rhs).tolist(),
                reads8=(opportunity*p[None,:]).tolist(),offers=opportunity.tolist())
