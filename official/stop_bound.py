"""Finite-record lower envelope of the cost product. This optimum uses future outcomes."""
import numpy as np


def optimistic(p,q,n,savings,residual):
    """Column zero is full continuation, then boundaries three, two and one.

    Scan the upper envelopes of lambda * s - r. Simultaneous changes are a single event.
    Work in total units and compare the exact product at both ends of each linear piece.
    """
    s=np.asarray(savings,np.longdouble)
    r=np.asarray(residual,np.longdouble)
    assert s.ndim==2 and s.shape==r.shape and s.shape[1]==4
    assert np.isfinite(s).all() and np.isfinite(r).all()
    assert (np.diff(s,axis=1)>=0).all() and (s[:,0]==0).all() and (r[:,0]==0).all()
    assert np.isfinite([p,q,n]).all() and min(p,q,n)>0
    x,y=np.longdouble(p)*n,np.longdouble(q)*n
    assert x>s[:,-1].sum() and y+r.min(1).sum()>0
    rows=np.arange(len(s))
    current=3-np.argmin(r[:,::-1],axis=1)
    first=current.copy()
    sx=s[rows,current].sum()
    ry=r[rows,current].sum()
    events=[]
    for _ in range(3):
        ds=s-s[rows,current,None]
        dr=r-r[rows,current,None]
        t=np.divide(dr,ds,out=np.full_like(ds,np.inf),where=ds>0)
        choice=3-np.argmin(t[:,::-1],axis=1)
        price=t[rows,choice]
        ids=np.flatnonzero(np.isfinite(price))
        if not len(ids):
            break
        k=choice[ids]
        events.append((price[ids],ids,k,ds[ids,k],dr[ids,k]))
        current[ids]=k
    assert np.array_equal(s[rows,current],s[:,-1])
    start=(x-sx)*(y+ry)
    best=start
    winner=first.copy()
    count=0
    if events:
        at,member,k,ds,dr=(np.concatenate(col) for col in zip(*events,strict=True))
        assert (at>0.).all() and (ds>0.).all()
        order=np.argsort(at,kind='stable')
        sorted_at=at[order]
        ends=np.flatnonzero(np.r_[sorted_at[1:]!=sorted_at[:-1],True])
        count=len(ends)
        xs=x-sx-np.cumsum(ds[order])[ends]
        ys=y+ry+np.cumsum(dr[order])[ends]
        assert (xs>0.).all() and (ys>0.).all()
        js=xs*ys
        j=int(js.argmin())
        if js[j]<best:
            best=js[j]
            ids=order[:ends[j]+1]
            np.maximum.at(winner,member[ids],k[ids])
    a=s[rows,winner].sum()
    b=r[rows,winner].sum()
    np.testing.assert_allclose(best,(x-a)*(y+b),rtol=2.e-12,atol=1.e-14)
    price=(y+b)/(x-a)
    z=price*s-r
    # Independently verify the supporting line at the chosen total price.
    np.testing.assert_allclose(z[rows,winner],z.max(1),rtol=1.e-10,atol=1.e-8)
    return dict(cost=float(best/(n*n)),saved=float(a),returned=float(b),price=float(price),
                counts=np.bincount(winner,minlength=4).tolist(),switches=count)
