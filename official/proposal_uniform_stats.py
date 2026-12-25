"""Transport unsplit starts to a uniform slot law. All contrasts use its own denominator."""
import numpy as np

TAGS=('review','holdout','direct')
AXES=('raw','adam')
NAMES=('current','uniform','flat','fitted','ordered')
SEED=7629131
REPS=10000


def reverse(q,slot,steps,values):
    """q is the actual sampling law. values already contains the square of p/q."""
    n=len(q)
    assert n and q.shape==(n,) and np.isfinite(q).all() and q.min()>=.5/n
    assert abs(q.sum()-1.)<1.e-10
    assert slot.shape==steps.shape==(len(values),) and values.shape[1:]==(2,)
    assert np.issubdtype(slot.dtype,np.integer) and np.all((slot>=0)&(slot<n))
    assert np.isfinite(values).all() and np.isfinite(steps).all() and np.all(steps>0.)
    r=n*q[slot]
    assert (r>=.5).all()
    z=np.column_stack((steps/r,r[:,None]*values))
    np.testing.assert_allclose(z[:,0]*r,steps,rtol=1.e-13,atol=1.e-13)
    np.testing.assert_allclose(z[:,1:]/r[:,None],values,rtol=1.e-13,atol=1.e-13)
    return z,r


def concentration(z,r):
    assert z.shape==(len(r),3) and len(r)>0 and r.min()>=.5
    assert np.isfinite(r).all() and np.isfinite(z).all() and (z[:,0]>0.).all()
    def one(a):
        u=float(abs(a).sum())
        m=float(abs(a).max())
        s=float(a.sum())
        return dict(sum=s,abs=u,max=m,negative=int((a<0).sum()),
                    max_share=m/u if u>0 else None,max_net=m/s if s>0 else None)
    w=1./r
    return dict(n=len(r),r_max=float(r.max()),inverse_max=float(w.max()),mass=float(w.mean()),
                ess=float(w.sum()**2/(w@w)),contributions=[one(a) for a in z.T])


def old_row(d):
    t=np.array(d['totals'],dtype=np.float64)
    assert t.shape==(288,16) and np.isfinite(t).all()
    assert np.all(t[:,0]>0.) and np.equal(t[:,0],np.floor(t[:,0])).all() and t[:,0].sum()==d['n']
    a=t[:,1:].reshape(len(t),len(NAMES),3)
    for i,name in enumerate(NAMES):
        s=d['influence']['names'][name]['contributions']
        np.testing.assert_allclose(a[:,i,:].sum(0),[x['sum'] for x in s],rtol=1.e-10,atol=1.e-8)
    x=np.column_stack((t[:,0],a[:,3],a[:,1]))
    v=d['comparison']
    assert v['valid'] and v['passed']
    p,ok=estimate(x.sum(0,keepdims=True))
    assert ok.all()
    obj=np.array(v['objective'])
    np.testing.assert_allclose(p[0],obj[3]/obj[1]-1.,rtol=1.e-10,atol=1.e-12)
    return x


def estimate(t):
    # Column order per batch: count, new (steps, raw, Adam), uniform (same).
    assert t.ndim==2 and t.shape[1]==7
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        a=t[:,1:].reshape(-1,2,3)/t[:,0,None,None]
        j=a[:,:,:1]*a[:,:,1:]
        y=j[:,0]/j[:,1]-1.
    ok=np.isfinite(t).all(1)&(t[:,0]>0)&(a>0).all((1,2))&(j>0).all((1,2))
    ok&=np.isfinite(j).all((1,2))&np.isfinite(y).all(1)
    return y,ok


def describe(t):
    a=t.sum(0)
    y,ok=estimate(a[None])
    assert ok.all()
    z=(a[1:]/a[0]).reshape(2,3)
    j=z[:,:1]*z[:,1:]
    return dict(n=int(a[0]),means=z.tolist(),cost=j.tolist(),change=y[0].tolist())


def analyze(tables,reps=REPS,seed=SEED):
    assert set(tables)==set(TAGS) and reps>1
    rng=np.random.default_rng(seed)
    points=[]
    draws=[]
    invalid={}
    info=dict(seed=seed,reps=reps,family=6)
    for key in TAGS:
        x=np.asarray(tables[key],dtype=np.float64)
        assert x.shape==(288,7) and np.isfinite(x).all()
        assert (x[:,0]>0.).all() and np.equal(x[:,0],np.floor(x[:,0])).all()
        point,ok=estimate(x.sum(0,keepdims=True))
        if not ok.all():
            return dict(info,valid=False,reason='nonpositive estimate',group=key)
        a=np.zeros((reps,x.shape[1]))
        for block in np.split(x,3):
            a+=rng.multinomial(96,np.full(96,1/96),size=reps)@block
        d,ok=estimate(a)
        invalid[key]=int((~ok).sum())
        draws.append(d)
        points.append(point[0])
    if sum(invalid.values()):
        return dict(info,valid=False,reason='invalid bootstrap',invalid=invalid)
    point=np.stack(points)
    draws=np.stack(draws,axis=1)
    sd=draws.std(axis=0,ddof=1)
    assert sd.shape==(3,2)
    if not np.isfinite(sd).all() or np.any(sd<=1.e-12):
        return dict(info,valid=False,reason='degenerate bootstrap')
    z=np.abs(draws-point)/sd
    critical=float(np.quantile(z.max((1,2)),.95))
    rows={}
    for i,key in enumerate(TAGS):
        rows[key]={}
        for j,axis in enumerate(AXES):
            m=float(point[i,j])
            e=float(sd[i,j])
            h=e*critical
            rows[key][axis]=dict(value=m,se=e,joint=[m-h,m+h])
    return dict(info,valid=True,critical=critical,rows=rows)
