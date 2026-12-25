"""Pre-action continuation policy, independent release probabilities and ranked capacity."""
from hashlib import sha256
import numpy as np
from sklearn import __version__
from sklearn.ensemble import HistGradientBoostingRegressor
from boundary_order import CAP

ALGORITHM=dict(loss='poisson',max_iter=64,learning_rate=.06,max_leaf_nodes=8,min_samples_leaf=256,
               early_stopping=False,random_state=762538)
TYPES=('continuous','binary')


def train(rows):
    """Rows are separate card records. Each reference opening enters the loss only once."""
    s=np.sum([r['base'] for r in rows],axis=0)
    price=s[2]/s[1]
    assert np.isfinite(price) and price>0.
    x=np.concatenate([r['fit'] for r in rows])
    t,y,_=np.concatenate([r['tail'] for r in rows]).T
    assert x.shape==(len(y),5) and len(y)>0 and np.isfinite(y).all() and t.min()>0.
    signed=y/(price*t)
    params=[]
    notes=[]
    for sign in (1,-1):
        z=np.maximum(0.,sign*signed)
        factor=float(np.average(z,weights=t))
        assert np.isfinite(factor)
        model=None
        if factor>0.:
            model=HistGradientBoostingRegressor(**ALGORITHM)
            model.fit(x,z/factor,sample_weight=t)
            assert model.n_iter_==ALGORITHM['max_iter']
        params.append((model,factor))
        notes.append(dict(nonzero=int((z>0.).sum()),scale=factor))
    a=sha256()
    for v in [x,t,y,s]:
        a.update(np.array(v.shape,dtype='<i8').tobytes())
        a.update(v.astype('<f8').tobytes())
    # Hash the fitted arrays with algorithm parameters. Never unpickle a fitted model.
    b=sha256()
    for model,k in params:
        b.update(np.float64(k).tobytes())
        if model is not None:
            b.update(model._baseline_prediction.tobytes())
            for group in model._predictors:
                assert len(group)==1
                for name in group[0].nodes.dtype.names:
                    b.update(name.encode())
                    b.update(group[0].nodes[name].tobytes())
    c=estimate(params,x)
    meta=dict(algorithm=ALGORITHM,sklearn=__version__,input=a.hexdigest(),model=b.hexdigest(),
              reference=int(s[0]),features=x.shape[1],eligible=len(x),steps=int(t.sum()),C=float(s[1]/s[0]),
              V=(s[2:4]/s[0]).tolist(),price=float(price),parts=notes,
              predicted=sha256(c.astype('<f8').tobytes()).hexdigest())
    return params,meta


def estimate(params,x):
    z=np.zeros(len(x))
    assert x.shape==(len(x),5) and np.isfinite(x).all()
    if len(x):
        for (model,k),sign in zip(params,(1,-1),strict=True):
            if model is not None:
                z+=sign*k*model.predict(x)
    assert np.isfinite(z).all()
    return np.maximum(z,0.)


def continuation(r):
    assert np.isfinite(r).all() and (r>=0.).all()
    return np.stack((np.clip(np.sqrt(r),.5,1.),np.where(r<.5,.5,1.)),1)


def obtain(p,f,h):
    """Exact P(F+K>=j) for j=1..H, with a single absorbing upper bucket."""
    assert p.ndim==1 and np.isfinite(p).all() and ((p>=.5)&(p<=1.)).all()
    assert isinstance(f,(int,np.integer)) and isinstance(h,(int,np.integer))
    assert 0<=h<=CAP and f>=0
    need=max(h-f,0)
    v=np.zeros(need+1)
    v[0]=1.
    if need:
        for u in p[p<1.]:
            nxt=v[:-1]*(1.-u)
            v[:-1]*=u
            v[1:]+=nxt
    np.testing.assert_allclose(v.sum(),1.,atol=2.e-12,rtol=0.)
    assert (v>=0.).all()
    a=np.r_[np.ones(min(h,f)),np.cumsum(v[:0:-1])[::-1]]
    a=np.clip(a,0.,1.)
    assert len(a)==h and (np.diff(a)<=0.).all()
    expected=v@np.minimum(h,f+np.arange(need+1))
    np.testing.assert_allclose(a.sum(),expected,rtol=2.e-12,atol=2.e-12)
    total=(1.-p).sum()
    extra=a[f:].sum()
    unused=total-extra
    assert unused>=-1.e-10
    return a,np.array([total,extra,max(0.,unused)])


def tail_risk(x,p):
    """First column contains positive saved steps, the others contain signed additional moments."""
    assert x.shape==(len(p),3) and ((p>=.5)&(p<=1.)).all()
    return x*np.column_stack((1.-p,1./p-1.,1./p-1.))


def measure(z,reference,real):
    p=continuation(reference)
    gear=continuation(real)
    f=z['fresh']
    pair=z['pair']
    h=len(pair)
    assert len(z['tail'])==len(p) and len(z['low'])==len(gear)
    low,high,detail=[],[],[]
    for j in range(2):
        low.append(tail_risk(z['tail'],p[:,j]).sum(0))
        chance,extra=obtain(gear[:,j],f,h)
        high.append(chance@pair)
        detail.append(extra)
    out=np.concatenate([z['base'],pair[:f].sum(0),*low,*high])
    assert out.shape==(23,) and np.isfinite(out).all()
    return out,np.stack(detail)


def place(params,rows):
    # Predict on contiguous batches for speed. Reference labels are neither inputs nor indices.
    def together(k):
        sizes=[len(r[k]) for r in rows]
        return np.split(estimate(params,np.concatenate([r[k] for r in rows])),np.cumsum(sizes)[:-1])
    refs,bids=together('fit'),together('low')
    need=[]
    rowsum=[]
    for z,a,b in zip(rows,refs,bids,strict=True):
        v,cap=measure(z,a,b)
        rowsum.append(v)
        need.append(cap)
    return np.array(rowsum),np.array(need),np.concatenate(refs)
