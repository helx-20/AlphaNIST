"""Estimate fixed-pool gradient components and simultaneous uncertainty."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from ratio_slope_pack import PROBE

NAMES=('mu','sd','pos','neg','clip','total')
B=10000
SEED=1440420


def components(q):
    u0,u10,u01,u11,pos,neg,real=np.moveaxis(q[...,:7],-1,0)
    mu=.5*((u10-u0)+(u11-u01))
    sd=.5*((u01-u0)+(u11-u10))
    assert np.allclose(u0+mu+sd+pos+neg,real,atol=1.e-10,rtol=1.e-10)
    return np.stack((mu,sd,pos,neg,pos+neg,real),-1)


def calculate(x):
    n=len(x)
    assert n==48 and x.shape==(n,3,20,12)
    assert np.isfinite(x).all()
    assert np.allclose(x[...,0],x[:,0,0,0,None,None],rtol=0,atol=1.e-14)
    assert np.allclose(x[:,:,0],x[:,0,0,None],rtol=0,atol=1.e-14)
    assert (x[...,7:]>=0.).all()
    assert (x[...,7:9].sum(-1)<=1.).all()
    assert (np.abs(x[...,3])<=x[...,9]+1.e-10).all()
    m=components(x)
    rows=m[:,:,1:].mean(2)-m[:,:,0]
    t=rows.mean(0)
    assert np.allclose(t[:,:4].sum(1),t[:,5],atol=1.e-10,rtol=1.e-10)
    rng=np.random.default_rng(SEED)
    ids=rng.integers(n,size=(B,n))
    p=np.zeros((B,n))
    np.add.at(p,(np.arange(B)[:,None],ids),1./n)
    r=(p@rows.reshape(n,18)).reshape(B,3,6)
    se=r.std(0,ddof=1)
    assert (se>0).all()
    c=np.quantile(np.max(np.abs((r-t)/se),axis=(1,2)),.95)
    u=x.mean(0)
    # Compute both replacement orders without re-evaluating other policies.
    a,b,d,e=np.moveaxis(u[...,:4],-1,0)
    order=np.stack((b-a,e-b,e-d,d-a),-1)
    order=order[:,1:].mean(1)-order[:,0]
    assert np.allclose((order[:,:2]+order[:,2:])*.5,t[:,:2])
    check=np.max(u[...,10:12],axis=(0,1))
    return dict(seed=SEED,B=B,n=n,critical=c,order=['nz','nd','no'],names=NAMES,
                table=np.stack((t,se,t-c*se,t+c*se),axis=-1).tolist(),
                endpoints=order.tolist(),max_rounding=check.tolist(),
                trace=m.mean(0).tolist(),raw=u.tolist())


if __name__=='__main__':
    root=Path(sys.argv[1])
    q=json.loads(root.read_text())
    assert q['tag']=='NormRoundFormalBasea' and q['n']==48 and q['collector']==PROBE
    z=calculate(np.array(q['by_pool']))
    z.update(source=hashlib.sha256(root.read_bytes()).hexdigest(),parent=q['source'])
    print('SLOPE',z['critical'],z['max_rounding'])
    with open(sys.argv[2],'x') as f:json.dump(z,f,sort_keys=True,separators=(',',':'),allow_nan=False)
