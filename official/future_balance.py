"""One joint coefficient pair with a two-axis optimality certificate and a held-out cost audit."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from fork_affine import AXES,COUNT,LIMIT,matrices,conditioning,solve

TESTS=('M1-BH1','M1-B1','M1-H1','M1-N1','M1-M0',
       'N0-U','N1-U','M0-N0','M1-M0/U','M1-U')
SEED=7625471
REPS=10000
FIXED={'N':[0.,0.],'B':[1.,0.],'H':[0.,1.],'BH':[1.,1.]}


def objective(z):
    """Minimize the worse change from equal coefficients over two convex quadratics."""
    assert z.shape==(2,3,3) and np.isfinite(z).all()
    np.testing.assert_allclose(z,z.transpose(0,2,1),rtol=1.e-12,atol=1.e-12)
    diag=[conditioning(p) for p in z]
    info=dict(conditioning=diag,losses=z.tolist(),limit=LIMIT,coef=None)
    if any(d['ratio'] is None or d['ratio']<=LIMIT for d in diag):
        return info
    e=np.array([1.,-1.,-1.])
    def point(alpha):
        mat=alpha*z[0]+(1.-alpha)*z[1]
        b=solve(mat)
        v=np.r_[1.,-b]
        change=np.einsum('i,kij,j->k',v-e,z,v+e)
        return float(change[0]-change[1]),change,b
    left=point(0.)
    right=point(1.)
    if left[0]<=0.:
        alpha=0.
    elif right[0]>=0.:
        alpha=1.
    else:
        lo,hi=0.,1.
        for _ in range(64):
            val=(lo+hi)/2.
            if point(val)[0]>0.:
                lo=val
            else:
                hi=val
        alpha=(lo+hi)/2.
    slope,d,b=point(alpha)
    lower=float(alpha*d[0]+(1.-alpha)*d[1])
    upper=float(d.max())
    assert np.isfinite([lower,upper,slope]).all() and upper<=1.e-10 and abs(upper-lower)<=1.e-10
    endpoints=[dict(coef=t[2].tolist(),change=t[1].tolist()) for t in (left,right)]
    info.update(coef=b.tolist(),alpha=alpha,change=d.tolist(),lower=lower,upper=upper,
                derivative=slope,endpoints=endpoints)
    return info


def digest(x):
    return sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()


def fit(x):
    assert x.shape==(96,COUNT)
    c,m=matrices(x.sum(0,keepdims=True))
    price=c[0]
    denom=price[0]*m[0,0,:,0,0]
    assert (denom>0.).all()
    z=price[1]*m[0,1]/denom[:,None,None]
    return dict(inputs=digest(x),prices=price.tolist(),normalization=denom.tolist(),**objective(z))


def values(x,coef):
    c,m=matrices(x)
    assert np.shape(coef)==(2,) and np.isfinite(coef).all()
    j={}
    for name,b in dict(M=coef,**FIXED).items():
        v=np.r_[1.,-np.asarray(b)]
        for t in (0,1):
            j[name+str(t)]=np.einsum('i,nsij,j->ns',v,m[:,t],v)*c[:,t,None]
    assert (x[:,4]>0.).all()
    j['U']=x[:,4:5]*x[:,5:7]/np.square(x[:,0:1])
    assert all(np.isfinite(y).all() and (y>0.).all() for y in j.values())
    delta=[]
    for i,k in enumerate(TESTS):
        a,b=k.split('/')[0].split('-')
        delta.append((j[a]-j[b])/j['N0' if i<5 else 'U'])
    # Two routes from uniform to the same corrected split, retaining the common units.
    ratio=j['N0']/j['U']
    np.testing.assert_allclose(delta[-1],delta[5]+delta[7]+delta[8],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(delta[-1],delta[6]+delta[3]*ratio,atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(delta[8],delta[4]*ratio,atol=1.e-12,rtol=1.e-12)
    return np.stack(delta,axis=1),j


def evaluate(x,coef):
    assert x.shape==(96,COUNT)
    rng=np.random.default_rng(SEED)
    r=rng.multinomial(96,np.full(96,1/96.),size=REPS)
    actual,j=values(x.sum(0,keepdims=True),coef)
    theta=actual[0]
    y=values(r@x,coef)[0]
    assert y.shape==(REPS,len(TESTS),2) and np.isfinite(y).all()
    se=y.std(0,ddof=1)
    active=se>1.e-14
    crit=None
    if active.any():
        crit=float(np.quantile(np.abs((y[:,active]-theta[active])/se[active]).max(1),.95))
    results={}
    tests={}
    for i,k in enumerate(TESTS):
        results[k]={}
        for l,axis in enumerate(AXES):
            v,s=map(float,(theta[i,l],se[i,l]))
            h=crit*s if active[i,l] else None
            results[k][axis]=dict(value=v,se=s,joint=[v-h,v+h] if h is not None else None)
        a,b=[results[k][axis]['joint'] for axis in AXES]
        tests[k]=a is not None and b is not None and a[1]<0. and b[1]<0.
    return dict(defined=int(active.sum()),critical=crit,values=results,checks=tests,
                improves=tests[TESTS[0]],individual=all(tests[k] for k in TESTS[1:4]),
                added=tests['M1-M0'],total=tests['M1-U'],inputs=digest(x),family=theta.size,draws=REPS,seed=SEED,
                costs={k:v[0].tolist() for k,v in j.items()})


def analyze(x):
    x=np.asarray(x,dtype=np.float64)
    assert x.shape==(192,COUNT)
    f=fit(x[:96])
    scores=None if f['coef'] is None else evaluate(x[96:],f['coef'])
    return dict(fit=f,scores=scores)


def run(folder):
    from future_note import validate
    _,_,full,pins=validate(folder)
    y=full['held']
    assert full['records'][192]['index']==26196 and full['records'][384]['index']==26292
    x=np.asarray(y['measure'],dtype=float)
    assert full['records'][-1]['index']==26387
    report=analyze(x)
    return dict(sources=pins,fit_batches=[26196,26291],test_batches=[26292,26387],
                counts=[[int(k) for k in a.sum(0)[[0,7]]] for a in np.split(x,2)],**report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=1))
