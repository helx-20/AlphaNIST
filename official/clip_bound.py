"""Lower bounds with set-dependent normalization, conditional on one of the saved pools."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def vertices(totals,sigma,n):
    assert sigma>0 and n>=4 and n%4==0
    w,d,r=np.asarray(totals)*np.array([.005,.005,.01])
    assert 0<w<1 and d>0 and 0<r<1-d*d
    smin=np.sqrt((1-r-d*d)*n/(n-1))+1.e-8/sigma
    smax=np.sqrt((1+r)*n/(n-1))+1.e-8/sigma
    x0,x1=1/smax,1/smin
    v=np.array([[x0,-d*x0,1.],[x1,-d*x1,1.],[x1,d*x1,1.],[x0,d*x0,1.]])
    return v,1+w


def minorant(gram,v,scale):
    """The supporting plane at any point gives a certificate, including for a singular Gram."""
    assert gram.shape[1:]==(3,3) and v.shape==(4,3) and scale>0
    assert np.isfinite(gram).all()
    h=(gram+gram.transpose(0,2,1))*.5
    radius=np.maximum(1.,np.max(abs(h),axis=(1,2)))
    assert (np.linalg.eigvalsh(h)[:,0]>=-1.e-8*radius).all()
    bound=np.zeros(len(h))
    edge=np.full(len(h),np.inf)
    for a,b in zip(v,np.roll(v,-1,axis=0),strict=True):
        delta=b-a
        den=delta@h@delta
        numer=-delta@h@a
        t=np.clip(np.divide(numer,den,out=np.zeros_like(den),where=den>0),0.,1.)
        y=a+t[:,None]*delta
        prod=np.einsum('ijk,ik->ij',h,y)
        q=np.einsum('ij,ij->i',y,prod)
        lower=2*(prod@v.T).min(1)-q
        bound=np.maximum(bound,lower)
        edge=np.minimum(q,edge)
    # An engineering allowance for double precision evaluation, not an interval arithmetic proof.
    bound=np.maximum(0.,bound-1.e-8*radius*(1+np.square(v).sum(1).max()))
    assert np.all(bound<=edge+1.e-8*radius)
    return bound/scale**2,edge/scale**2


def floor(values,rho):
    """Each column has marginal probability at least rho / 4; fill up to probability 1."""
    assert 0<=rho<=1 and len(values)%4==0 and np.all(values>=0)
    n=len(values)//4
    p=rho/4
    y=np.sort(values)
    remaining=n*(1-rho)
    extra=np.clip(remaining-(1-p)*np.arange(len(values)),0.,1-p)
    assert abs(extra.sum()-remaining)<1.e-7
    return float((extra+p)@y)


def read(folder,i):
    f=folder/f'scatter-{i}.pt'
    a=torch.load(f,map_location='cpu',weights_only=True)
    assert i==a['index'] and a['model']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    assert a['gram'].shape==a['rows'].shape==(16384,3,3)
    assert a['denominator'].shape==(4,2)
    n=32*4096
    v,b=vertices(a['limits'].numpy(),a['scale'],n)
    lo,hi=minorant(a['gram'].numpy(),v,b)
    coef=3/(n*(n-1))
    ceiling=coef*hi.sum()/4
    norm=a['denominator'].abs().max(0).values.tolist()
    assert norm[1]<.01 and norm[0]<.001
    lower=coef*lo.sum()/4
    assert 0<lower<=ceiling<1.01*a['shuffle']
    assert torch.isfinite(a['average']).all()
    r=dict(index=i,source=a['source'],digest=hashlib.sha256(f.read_bytes()).hexdigest(),
           normalized_limits=(a['limits'].numpy()*[.005,.005,.01]).tolist(),
           vertices=v.tolist(),weight=b,bound=float(lower),edge=float(ceiling),
           within=a['within'],shuffle=a['shuffle'],gap=norm)
    return r,a['average'],lo*coef


def excluded(cost,target):
    """Optimal relaxation for a fixed number of never chosen columns across finite pools."""
    x=np.sort(np.asarray(cost,dtype=float),axis=1)
    pools,n=x.shape
    assert 0<=target and n%4==0 and x.min()>=0
    # Omit a large entry, put that visit in the next cheapest free position.
    count=n*3//4
    gain=(x[:,::-1][:,:count]-np.repeat(x[:,:n//4],3,axis=1))/4
    assert (gain>=0).all() and (np.diff(gain,axis=1)<=0).all()
    ranked=np.sort(gain.ravel())[::-1]
    raw=x.sum()/4/pools
    remaining=raw-np.r_[0.,np.cumsum(ranked)]/pools
    np.testing.assert_allclose(remaining[-1],x[:,:n//4].sum()/pools)
    need=np.flatnonzero(remaining<=target)
    if not len(need):
        return None
    k=int(need[0])
    return dict(count=k,available=n*pools,share=1-target/raw,
                previous=float(remaining[k-1]) if k else None,
                with_k=float(remaining[k]),threshold=target)


def summarize(folder):
    info,vectors,cost=zip(*(read(folder,i) for i in range(980700,980706)),strict=True)
    v=torch.stack(vectors)
    center=v.mean(0)
    between=(v-center).square().sum(1)
    for x,d in zip(info,between,strict=True):
        x['between']=float(d)
    mean={k:float(np.mean([x[k] for x in info])) for k in ('within','between','shuffle','bound','edge')}
    mean['total']=mean['between']+mean['within']+mean['shuffle']
    mean['fraction']=mean['bound']/mean['total']
    def value(rho):
        return float(np.mean([floor(a,rho) for a in cost]))/mean['total']
    a,b=0.,1.
    assert abs(value(1.)-mean['fraction'])<1.e-10
    if value(a)<=.5<value(b):
        for _ in range(32):
            m=(a+b)*.5
            if value(m)>.5:
                b=m
            else:
                a=m
        span=[a,b]
    else:
        span=None
    curve=[[rho,value(rho)] for rho in (0.,.25,.5,.75,.8,.9,1.)]
    return dict(pools=list(info),summary=mean,threshold=span,curve=curve,excluded=excluded(cost,mean['total']*.5))


if __name__=='__main__':
    result=summarize(Path(sys.argv[1]))
    print(result['summary'],result['threshold'],result['curve'])
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False,indent=2)
        f.write('\n')
