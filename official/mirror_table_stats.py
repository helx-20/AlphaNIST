"""Bench each arm against a paired uniform reference, without pairing different reset laws."""
import numpy as np
from fork_total import pack,evaluate
from mirror_stats import metrics

TABLES=('risk','ten','slot')
AXES=('raw','adam')
PAIRS=(('ten','risk'),('slot','risk'),('slot','ten'))
WITHIN=('N-U','I-U','M-U','I-N','M-N','M-I')
CROSS=('M-U','M-I')
COLUMNS=tuple(a+':'+b for a in TABLES for b in WITHIN)+tuple(a+'-'+b+':'+k for a,b in PAIRS for k in CROSS)
SEED=7625472
REPS=10000


def unpack(raw,reference):
    z=np.asarray(raw,dtype=float)
    x=pack('mirror',z,reference)
    assert x.shape==(len(z),16)
    r=evaluate(x.sum(0,keepdims=True))[1]
    old=metrics(z.sum(0,keepdims=True))
    np.testing.assert_allclose(r[:,[2,1]].transpose(0,2,1),old[:,:,:2],atol=1.e-12,rtol=1.e-12)
    return x


def contrasts(t):
    assert t.ndim==3 and t.shape[1:]==(3,2) and np.isfinite(t).all()
    n,i,m=t.transpose(1,0,2)
    return np.stack([n,i,m,i-n,m-n,m-i],1)


def combine(t):
    assert len(t)==len(TABLES)
    data={k:contrasts(a) for k,a in zip(TABLES,t,strict=True)}
    diffs=[(data[left]-data[right])[:,[WITHIN.index(k) for k in CROSS]]
           for left,right in PAIRS]
    np.testing.assert_allclose(diffs[2],diffs[1]-diffs[0],rtol=1.e-11,atol=1.e-12)
    return np.concatenate([*data.values(),*diffs],axis=1)


def compare(*groups):
    assert len(groups)==len(TABLES)
    rng=np.random.default_rng(SEED)
    means=[]
    boot=[]
    details={}
    for name,x in zip(TABLES,groups,strict=True):
        assert x.shape==(288,16) and np.isfinite(x).all()
        s=x.sum(0)
        total,within,cost,uniform=evaluate(s[None])
        means.append(total)
        draws=np.zeros((REPS,16))
        for block in np.split(x,3):
            draws+=rng.multinomial(96,np.full(96,1./96),size=REPS)@block
        boot.append(evaluate(draws)[0])
        ess=s[8]**2/s[9]
        assert 0.<ess<=s[0]*(1.+1.e-10)
        details[name]=dict(reference=int(s[0]),candidate=int(s[4]),ratio=float(s[8]/s[0]),ess=float(ess),
                           within=within[0].tolist(),cost=cost[0].tolist(),baseline=uniform[0].tolist(),
                           duration=float(s[1]/s[0]),base=(s[2:4]/s[0]).tolist(),
                           independent=(s[10:13]/s[4]).tolist(),opposite=(s[13:16]/s[4]).tolist())
    theta=combine(means)[0]
    sim=combine(boot)
    assert sim.shape==(REPS,len(COLUMNS),len(AXES)) and theta.size==48
    se=sim.std(axis=0,ddof=1)
    active=se>1.e-14
    k=None
    if active.any():
        k=float(np.quantile(np.abs((sim[:,active]-theta[active])/se[active]).max(1),.95))
    rows={}
    checks={}
    for i,name in enumerate(COLUMNS):
        rows[name]={}
        for j,label in enumerate(AXES):
            a,b=map(float,(theta[i,j],se[i,j]))
            ci=[a-k*b,a+k*b] if active[i,j] else None
            rows[name][label]=dict(value=a,se=b,joint=ci)
        u,v=[rows[name][j]['joint'] for j in AXES]
        checks[name]=u is not None and v is not None and u[1]<0. and v[0]<=0.
    status={}
    for name in TABLES:
        extra=all(checks[name+':'+key] for key in ('M-I','M-N'))
        status[name]=dict(additional=extra,combined=extra and checks[name+':M-U'])
    return dict(details=details,checks=checks,values=rows,gate=status,seed=SEED,draws=REPS,critical=k,
                family=theta.size,defined=int(active.sum()))
