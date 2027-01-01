"""Pre-specified paired inference for the larger pool, individual sign per pair of pools."""
import json
from pathlib import Path
import sys
import numpy as np
from ranked_pack import N,METHODS,ORIGIN,CERT,VERSION,RAW,valid,digest

CONTRASTS=((1,0),(2,0),(3,0),(4,0),(5,0),(6,0),(7,0),(2,1),(5,4),(7,6),(6,4),(7,5),(4,3))
FIELDS=('first','within','total','mse','unit','unit_between','unit_within')
SEED=970254
DRAWS=10000


def read(p):
    d=json.loads(p.read_bytes())
    assert d['part']=='formal' and d['n']==N and d['methods']==list(METHODS)
    assert d['solver']==VERSION and d['actor']==ORIGIN and d['screen']==CERT and d['law']==RAW
    assert len(d['files'])==9*N and len(set(d['files'].values()))==9*N
    for s in (d['initial'],d['launch'],d['log'],d['terminal'],*d['files'].values()):valid(s)
    c=np.asarray(d['counts'])
    assert c.shape==(N*4,2,3,5) and not c[...,0].any() and (c[...,1]==c[...,2:].sum(-1)).all()
    g,w,r,t=(np.asarray(d[k]) for k in ('gram','within','rates','length'))
    assert g.shape==(3,N,8,N,8) and w.shape==(3,N,8) and r.shape==(N,2,8,20) and t.shape==(2,N,2,8)
    assert all(np.isfinite(a).all() for a in [g,w,r,t]) and w.min()>=-1.e-14 and t.min()>0 and r.min()>0
    a=g.reshape(3,N*8,N*8)
    assert np.allclose(a,a.transpose(0,2,1),rtol=1.e-10,atol=1.e-12) and np.linalg.eigvalsh(a).min()>-1.e-10
    second=np.einsum('kiqiq->kiq',g)+w/2
    np.testing.assert_allclose(second[:2],(t*t).mean(2),rtol=1.e-10,atol=1.e-12)
    np.testing.assert_allclose(second[2],1.,atol=1.e-10,rtol=0)
    gauge=np.asarray(d['gauge'])
    frozen=np.asarray(d['frozen'])
    assert gauge.shape==(N,2,8,20,7) and frozen.shape==(N,8)
    assert np.isfinite(gauge).all() and np.isfinite(frozen).all()
    assert (frozen[:,0:1]==frozen[:,:3]).all() and (frozen[:,3:4]==frozen[:,3:6]).all()
    assert (frozen[:,6:7]==frozen[:,6:]).all()
    p,q,raw,clip,mass,entropy,actor=np.moveaxis(gauge,-1,0)
    assert (p[...,0]==.05482359603047371).all() and (p[...,1:]==q[...,:-1]).all()
    assert (p>0).all() and (q>0).all() and (mass>0).all()
    assert np.all(raw*clip>=0.) and (np.abs(clip)<=np.abs(raw)*(1.+1.e-6)).all()
    np.testing.assert_allclose(np.mean(mass,axis=-1),1.,atol=1.e-7,rtol=0)
    np.testing.assert_allclose(-.006*mass/p,entropy,atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(entropy+actor,raw,atol=1.e-12,rtol=1.e-12)
    return g,w,r,t,c,gauge,frozen


def scales(gauge,frozen):
    p,q,raw,clip,mass,entropy,actor=np.moveaxis(gauge,-1,0)
    def describe(s):
        def avg(x):return x[...,s].mean(axis=(0,1,3)).tolist()
        return dict(gradient=avg(raw),actor=avg(actor),entropy=avg(entropy),clipped=avg(clip),
                    increase=avg(q>p),negative=avg(raw<0),mass=avg(mass),
                    shift=(q-p)[...,s].sum(axis=3).mean(axis=(0,1)).tolist())
    return dict(initial=float(p[0,0,0,0]),frozen=frozen.mean(0).tolist(),
                frozen_negative=(frozen<0).mean(0).tolist(),
                first=describe(slice(0,1)),rest=describe(slice(1,20)),overall=describe(slice(0,20)),
                start_shift=(raw[...,0]-frozen[:,None,:]).mean((0,1)).tolist(),
                start_rmse=np.sqrt(np.mean((raw[...,0]-frozen[:,None,:])**2,axis=(0,1))).tolist())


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


def metric(g,w):
    t,a,b,d=moments(g,w)
    measures=np.stack((t[0],a[1],t[1],t[1],t[2],b[2],a[2]))
    den=[];num=[]
    for i,j in CONTRASTS:
        v=measures[:,i].copy()
        v[3]+=d[1,i,i]+d[1,j,j]-d[1,i,j]-d[1,j,i]
        den.append(measures[:,j])
        num.append(v)
    den,num=np.array(den),np.array(num)
    out=np.full_like(num,np.nan)
    return np.divide(num,den,out=out,where=den>0)


def estimate(g,w):
    n=w.shape[1]
    point=metric(g,w)
    cases=[]
    for i in range(n):
        s=np.arange(n)!=i
        cases.append(metric(g[:,s,:,:,:][:,:,:,s,:],w[:,s,:]))
    cases=np.stack(cases)
    ok=np.isfinite(cases).all(0)&np.isfinite(point)
    full=point[ok]
    leave=cases[:,ok]
    assert len(full)>0
    h=np.sqrt((n-1)/n)*(leave.mean(0)-leave)
    se=np.linalg.norm(h,axis=0)
    perm=np.random.default_rng(SEED).choice([-1.,1.],size=(DRAWS,n))
    active=se>0
    assert active.any()
    score=np.max(np.abs(perm@(h[:,active]/se[active])),axis=1)
    crit=float(np.quantile(score,.95,method='higher'))
    ci=np.full((*point.shape,3),np.nan)
    ci[ok]=np.stack((se,full-crit*se,full+crit*se),1)
    pairs={}
    for e,(i,j) in enumerate(CONTRASTS):
        row={}
        for m,name in enumerate(FIELDS):
            row[name]=None if not ok[e,m] else dict(ratio=float(point[e,m]),se=float(ci[e,m,0]),
                                                     interval=ci[e,m,1:].tolist())
        def gain(k):return row[k] is not None and row[k]['interval'][1]<1.
        row['passed']=gain('total') and gain('mse')
        row['steadier']=gain('unit')
        pairs[METHODS[i]+'_vs_'+METHODS[j]]=row
    return dict(critical=crit,estimated=int(ok.sum()),results=pairs)


def summarize(path):
    g,w,r,length,c,gauge,frozen=read(path)
    t,a,b,_=moments(g,w)
    return dict(source=digest(path),seed=SEED,draws=DRAWS,n=w.shape[1],methods=METHODS,
                steps=N*4*8192*96,rows=[262144]*3+[524288]*3+[1048576]*2,scale=scales(gauge,frozen),
                counts=c.sum(axis=(0,1)).tolist(),rates=r.mean((0,1,3)).tolist(),length=length.mean((1,2)).tolist(),
                total=t.tolist(),order=a.tolist(),between=b.tolist(),**estimate(g,w))


if __name__=='__main__':
    result=summarize(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False,indent=2)
    print(result['critical'],result['estimated'])
    for k,r in result['results'].items():
        print(k,r['passed'],r['steadier'],*[None if not r[v] else round(r[v]['ratio'],5) for v in FIELDS])
