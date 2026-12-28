"""Match the original projection and minimize eight-window error on calibration blocks only."""
import numpy as np
import torch
from math import prod
from hist_axis import projection
from hist_stats import WINDOWS,FIELDS,decision,weighted,packed
from variance_stats import simultaneous

SEED=95261231
ARMS=('trace','axis')
KEYS=('a',)+tuple(t+'_'+k for t in ARMS for k in FIELDS)


def bases(x,shapes,axes):
    """Rows stand for columns of B. Work in raw coordinates even for the Adam metric."""
    assert x.ndim==2 and x.shape[0]==3 and x.dtype==torch.double
    assert torch.isfinite(x).all() and len(shapes)==len(axes)
    p=torch.empty_like(x)
    sizes=list(map(prod,shapes))
    for src,dst,ax in zip(x.split(sizes,1),p.split(sizes,1),axes,strict=True):
        if ax is None:
            dst.copy_(src)
        else:
            unit,zero=ax
            u=src.reshape(len(x),*unit.shape)
            dst.copy_(torch.where(zero,u,unit*(u*unit).sum(-1,keepdim=True)).flatten(1))
    both=torch.cat((p,x-p))
    assert torch.isfinite(both).all()
    return x,both


def stats(rows,n):
    """Use uncentered products stored at fit time. No penalty or post-hoc rescaling."""
    assert n>WINDOWS and WINDOWS==8
    q=np.asarray(rows['sum_gram'],dtype=float)
    t=np.asarray(rows['same'],dtype=float)
    d=len(q)
    assert q.shape==t.shape==(d,d) and d in (3,6)
    assert np.isfinite(q).all() and np.isfinite(t).all()
    for v in (q,t):
        np.testing.assert_allclose(v,v.T,rtol=1.e-11,atol=1.e-13*np.abs(v).max())
    s=(t-q/n)/(n-1)
    k=(q-t)/(n*(n-1))
    h=k+s/WINDOWS
    np.testing.assert_allclose(h,q/n**2+(1./WINDOWS-1./n)*s,rtol=1.e-11,atol=1.e-14*np.abs(h).max())
    return s,k,h


def solve(rows,n):
    s,k,h=stats(rows,n)
    e=np.array([1.,0.,0.]*(len(k)//3))
    r=k@e
    a=float(e@r)
    assert a>0.,('nonpositive signal',a)
    chol=np.linalg.cholesky(h)
    v=np.linalg.solve(chol.T,np.linalg.solve(chol,r))
    c=v*(a/float(r@v))
    assert np.isfinite(c).all()
    np.testing.assert_allclose(c@r,a,rtol=1.e-10,atol=0.)
    np.testing.assert_allclose(h@c,r*a/(r@v),rtol=1.e-9,atol=1.e-11*np.abs(h).max())
    value=float(c@s@c/WINDOWS+(c-e)@k@(c-e))
    base=float(e@s@e/WINDOWS)
    assert base>0 and value<=base*(1.+1.e-10)
    np.testing.assert_allclose(value,c@h@c-a,rtol=1.e-10,atol=1.e-11*base)
    return dict(coeff=c.tolist(),condition=float(np.linalg.cond(h)),signal=a,base=base,loss=value)


def fit(store,n):
    simple=stats(store['trace'],n)
    both=stats(store['axis'],n)
    for a,b in zip(simple,both,strict=True):
        tol=1.e-10*np.abs(a).max()
        np.testing.assert_allclose(b[:3,3:],0.,atol=tol)
        np.testing.assert_allclose(a,b[:3,:3]+b[3:,3:],rtol=1.e-10,atol=tol)
    q={k:solve(store[k],n) for k in ARMS}
    for name in ('base','signal'):
        np.testing.assert_allclose(q['trace'][name],q['axis'][name],rtol=1.e-9)
    assert q['axis']['loss']<=q['trace']['loss']+1.e-10*q['axis']['base']
    return q


def collect(stream,shapes,moment):
    axis=projection(moment,shapes)
    products=[moment.new_zeros((d,d)) for d in (3,6)]
    sums=[moment.new_zeros((d,len(moment))) for d in (3,6)]
    n=0
    for x in stream:
        n+=1
        for j,u in enumerate(bases(x,shapes,axis)):
            products[j].addmm_(u,u.T)
            sums[j].add_(u)
    rows={t:dict(same=v.tolist(),sum_gram=(u@u.T).tolist())
          for t,v,u in zip(ARMS,products,sums,strict=True)}
    return dict(blocks=n,moments=rows,law=fit(rows,n))


def apply(stream,count,shapes,moment,law):
    axis=projection(moment,shapes)
    c=[moment.new_tensor(law[t]['coeff']) for t in ARMS]
    y=moment.new_empty((3,count,len(moment)))
    n=0
    for x in stream:
        assert n<count
        y[0,n]=x[0]
        for j,u in enumerate(bases(x,shapes,axis)):
            y[j+1,n]=c[j]@u
        n+=1
    assert n==count and torch.isfinite(y).all()
    return y


def gram(y,scale,block=32768):
    assert y.ndim==3 and len(y)==3 and y.shape[2:]==scale.shape
    assert torch.isfinite(scale).all() and (scale>0.).all() and block>0
    g=y.new_zeros((2,5,y.shape[1],y.shape[1]))
    for i in range(0,len(scale),block):
        sl=slice(i,i+block)
        part=y[:,:,sl].contiguous()
        for j,x in enumerate((part,part*scale[sl])):
            for k,(l,r) in enumerate(((0,0),(0,1),(1,1),(0,2),(2,2))):
                g[j,k].addmm_(x[l],x[r].T)
    assert torch.isfinite(g).all()
    return g.numpy()


def analyze(pair,reps=10000):
    assert pair.shape==(192*191//2,2,8) and np.isfinite(pair).all()
    rows=[weighted(pair,np.ones((1,192)))]
    rng=np.random.default_rng(SEED)
    for i in range(0,reps,96):
        w=rng.multinomial(96,np.full(96,1./96),size=(min(reps-i,96),2)).reshape(-1,192)
        rows.append(weighted(pair,w.astype(float)))
    d=simultaneous(np.concatenate(rows),KEYS,SEED)
    d['decision']={m:{t:decision(z,t) for t in ARMS} for m,z in d['scales'].items()}
    assert d['family']==38
    return d
