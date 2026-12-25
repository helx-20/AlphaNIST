"""Uniform starts as a common unsplit reference, paired only within each independent experiment."""
import numpy as np

SOURCES=('loan','mirror')
ARMS=(('none','half','open','dense','large'),('none','independent','opposite'))
AXES=('raw','adam')
SEED=7625391
N=10000


def transport(ref,q):
    slot=ref['slot'].numpy()
    t=ref['steps'].numpy()
    g=ref['values'].numpy()
    assert slot.shape==t.shape==(len(g),) and g.shape==(len(t),2)
    assert slot.dtype.kind in 'iu' and (slot>=0).all() and (slot<len(q)).all()
    assert np.isfinite(g).all() and (t>0).all()
    u=1./(len(q)*q[slot])
    assert np.isfinite(u).all() and (u>0).all() and u.max()<=2.+1.e-8
    return np.r_[u@t,(g/u[:,None]).sum(0),u.sum(),u@u],(float(u.min()),float(u.max()))


def pack(name,old,adjusted):
    assert name in SOURCES
    a=np.asarray(old,dtype=np.float64)
    y=np.asarray(adjusted,dtype=np.float64)
    assert a.ndim==2 and y.shape==(len(a),5)
    assert a.shape[1]==(17 if name=='loan' else 14)
    # Mirror stores opposite, mean of two independent pair ledgers, and AC alone.
    choices=a[:,5:].reshape(len(a),-1,3)
    if name=='mirror':
        choices=choices[:,[1,0],:]
    x=np.concatenate((a[:,:5],y,choices.reshape(len(a),-1)),1)
    assert np.isfinite(x).all() and (x[:,[0,1,4,5,8,9]]>0.).all()
    return x


def evaluate(x):
    x=np.asarray(x,dtype=float)
    assert x.ndim==2 and x.shape[1] in (22,16) and np.isfinite(x).all()
    n=x[:,0:1]
    base=x[:,1:4]/n
    uniform=x[:,5:8]/n
    extra=(x[:,10:]/x[:,4:5]).reshape(len(x),-1,3)
    assert (extra[:,:,0]>=0).all()
    changes=np.concatenate((np.zeros((len(x),1,3)),extra),axis=1)
    now=base[:,None,:]+np.array([1.,-1.,-1.])*changes
    assert (now>0).all() and (uniform>0).all()
    score=now[:,:,:1]*now[:,:,1:]
    denominator=uniform[:,0:1]*uniform[:,1:]
    within=score/score[:,0:1]-1.
    total=score/denominator[:,None,:]-1.
    np.testing.assert_allclose(1.+total,(1.+within)*(1.+total[:,0:1]),rtol=1.e-12,atol=1.e-13)
    assert np.isfinite(total).all()
    return total,within,score,denominator


def infer(first,second):
    rng=np.random.default_rng(SEED)
    means=[]
    sampling=[]
    detail={}
    for name,units,labs in zip(SOURCES,(first,second),ARMS,strict=True):
        assert len(units)==288
        s=units.sum(0)
        v,w,c,u=evaluate(s[None])
        draws=np.zeros((N,len(s)))
        for section in np.split(units,3):
            draws+=rng.multinomial(96,np.full(96,1./96),size=N)@section
        means.append(v[0])
        sampling.append(evaluate(draws)[0])
        ess=s[8]**2/s[9]
        assert 0<ess<=s[0]*(1.+1.e-10)
        detail[name]=dict(arms=list(labs),reference=int(s[0]),candidates=int(s[4]),ratio_mean=float(s[8]/s[0]),
                          ess=float(ess),within=w[0].tolist(),J=c[0].tolist(),uniform=u[0].tolist())
    d=np.concatenate(means)
    err=np.concatenate(sampling,1)-d
    assert d.shape==(8,2) and err.shape==(N,8,2)
    se=err.std(0,ddof=1)
    assert (se>1.e-14).all() and np.isfinite(se).all()
    crit=float(np.quantile(np.max(np.abs(err/se),axis=(1,2)),.95))
    items={}
    for j,name in enumerate(name+'/'+k for name,a in zip(SOURCES,ARMS,strict=True) for k in a):
        lo,hi=d[j]-crit*se[j],d[j]+crit*se[j]
        flag=-1 if hi[0]<0 and lo[1]<=0 else 1 if lo[0]>0 and hi[1]>=0 else 0
        items[name]=dict(value=d[j].tolist(),low=lo.tolist(),high=hi.tolist(),se=se[j].tolist(),direction=flag)
    return dict(seed=SEED,reps=N,family=16,critical=crit,detail=detail,items=items)
