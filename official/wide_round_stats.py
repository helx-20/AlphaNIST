"""Paired inference across replays, with a single max statistic for the 18 primary comparisons."""
import json,sys
from pathlib import Path
import numpy as np
from wide_round_pack import METHODS,N,ORIGIN,CERT,VERSION,RAW,valid,digest

CONTRASTS=((1,0),(2,0),(3,0),(2,1),(3,1),(3,2))
FIELDS=('first','total','mse')
SEED=147113
DRAWS=10000


def unpack(d):
    assert d['part']=='formal' and d['n']==N and d['methods']==list(METHODS)
    assert d['solver']==VERSION and d['actor']==ORIGIN and d['screen']==CERT and d['law']==RAW
    assert len(d['files'])==9*N and len(set(d['files'].values()))==9*N
    for h in [d['launch'],d['log'],d['terminal'],d['initial'],*d['files'].values()]:valid(h)
    assert len(d['usage'])==N*2*4
    for i,row in enumerate(d['usage']):
        assert len(row)==2
        for usage in row:
            assert len(usage)==(1,1,2,4)[i%4] and min(usage)>0 and sum(usage)==32768*20
    take=lambda k:np.asarray(d[k],dtype='d')
    g,w=take('gram')[:2],take('within')[:2]
    c=take('counts')
    assert c.shape==(4*N,2,3,5) and not c[:,:,:,0].any() and (c[:,:,:,1]==c[:,:,:,2:].sum(3)).all()
    assert g.shape==(2,N,4,N,4) and w.shape==(2,N,4)
    assert np.isfinite(w).all() and w.min()>=-1.e-14
    assert np.isfinite(g).all() and np.allclose(g,g.transpose(0,3,4,1,2),rtol=1.e-12,atol=1.e-12)
    l=take('length')
    assert l.shape==(2,N,2,4) and np.isfinite(l).all()
    assert np.allclose(np.einsum('kijij->kij',g)+w/2,np.square(l).mean(2),rtol=1.e-11,atol=1.e-13)
    t=take('gauge')
    assert t.shape==(N,2,4,20,7) and np.isfinite(t).all()
    p,q,raw,clipped,mass,ent,policy=np.moveaxis(t,-1,0)
    assert (p[:,:,:,0]==.05482359603047371).all() and (p[:,:,:,1:]==q[:,:,:,:-1]).all()
    assert (p>0).all() and (q>0).all() and (mass>0).all()
    beta=np.zeros(4)
    assert np.max(abs(ent+beta[None,None,:,None]*mass/p))<1.e-10
    assert np.max(abs(raw-ent-policy))<1.e-10
    assert (raw*clipped>=0).all() and (abs(clipped)<=abs(raw)*(1.+1.e-6)).all()
    action=lambda a:np.asarray(a.astype('f')*np.float32(.4),dtype='d')
    paths=np.log(action(q))-np.log(action(p))
    ratio=np.log(action(q[:,:,:,-1])/action(p[:,:,:,0]))
    assert np.allclose(paths.sum(-1),ratio,atol=1.e-12,rtol=0.)
    assert (take('rates')>0.).all() and take('rates').shape==(N,2,4,20)
    assert take('errors').shape==(64,3) and (take('errors')<np.array([5.e-5,1.e-5,1.e-5])).all()
    return g,w,paths.mean(1),np.stack((policy*p,ent*p,clipped*p),-1).mean((0,1))


def moments(g,w):
    n=g.shape[1]
    assert n>1
    diag=np.einsum('kijil->kjl',g)
    cross=(g.sum(axis=(1,3))-diag)/(n*(n-1))
    order=w.mean(1)
    signal=np.diagonal(cross,axis1=1,axis2=2)
    total=np.diagonal(diag,axis1=1,axis2=2)/n+order/2-signal
    between=total-order
    return total,order,between,cross


def metric(g,w,change):
    t,_,_,d=moments(g,w)
    assert t.min()>0
    return np.array([[t[0,i]/t[0,j],t[1,i]/t[1,j],
                      (t[1,i]+d[1,i,i]+d[1,j,j]-d[1,i,j]-d[1,j,i])/t[1,j]]
                     for i,j in CONTRASTS])


def estimate(g,w,change):
    n=w.shape[1]
    assert n>2 and change.shape==(n,4)
    point=metric(g,w,change)
    leave=[]
    for i in range(n):
        s=np.arange(n)!=i
        leave.append(metric(g[:,s,:,:,:][:,:,:,s,:],w[:,s,:],change[s]))
    leave=np.stack(leave).reshape(n,-1)
    assert point.shape==(6,3) and np.isfinite(leave).all()
    h=np.sqrt((n-1)/n)*(leave.mean(0)-leave)
    se=np.linalg.norm(h,axis=0)
    active=se>0
    perm=np.random.default_rng(SEED).standard_normal((DRAWS,n))
    score=np.max(np.abs(perm@(h[:,active]/se[active])),axis=1)
    crit=float(np.quantile(score,.95,method='higher'))
    se=se.reshape(point.shape)
    pairs={}
    for k,(i,j) in enumerate(CONTRASTS):
        pairs[METHODS[i]+'-'+METHODS[j]]={
           name:dict(value=float(point[k,m]),se=float(se[k,m]),
                     interval=[float(point[k,m]+sign*crit*se[k,m]) for sign in (-1,1)])
           for m,name in enumerate(FIELDS)}
    return pairs,crit,int(active.sum())


def summarize(p):
    data=json.loads(p.read_bytes())
    g,w,paths,pressure=unpack(data)
    t,a,b,d=moments(g,w)
    pairs,c,active=estimate(g,w,paths.sum(-1))
    assert np.allclose(a+b,t)
    return dict(source=digest(p),n=N,steps=N*4*4096*96*2,methods=METHODS,draws=DRAWS,
                seed=SEED,active=active,critical=c,results=pairs,counts=np.array(data['counts']).sum((0,1)).tolist(),
                total=t.tolist(),order=a.tolist(),between=b.tolist(),paths=paths.mean(0).tolist(),
                log_pressure=pressure.tolist(),peak_errors=np.array(data['errors']).max(0).tolist())


if __name__=='__main__':
    doc=summarize(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(doc,f,sort_keys=True,allow_nan=False,separators=(',',':'))
    print(doc['critical'],doc['active'],doc['steps'])
    for k,r in doc['results'].items():
        print(k,*[round(r[t]['value'],7) for t in FIELDS])
