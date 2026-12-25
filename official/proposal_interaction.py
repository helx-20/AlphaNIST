"""Direct split costs on two distinct batches and an unsplit reverse transport on the second."""
import numpy as np

LIMITS=(4,8,16,32)
SEED=7629125
NAMES=('none','both16',*[f'within{k}' for k in LIMITS],*[f'interaction{k}' for k in LIMITS],
       'reverse','residual')
AXES=('raw','adam')
PAIRS=24


def ledger(z,slot,steps,values,ratio):
    # ratio is old proposal / new proposal, indexed by start slot.
    assert values.shape==(len(slot),2) and slot.shape==steps.shape and len(steps)==z[0]
    assert np.isfinite(values).all() and np.all(steps>0.) and np.all(ratio>0.)
    assert np.isfinite(ratio).all() and ((slot>=0)&(slot<len(ratio))).all()
    r=ratio[slot]
    np.testing.assert_allclose(z[1:4],np.r_[steps.sum(),values.sum(0)],rtol=1.e-11,atol=1.e-10)
    return np.r_[(steps*r).sum(),(values/r[:,None]).sum(0),r.sum(),r@r]


def costs(x):
    assert x.ndim==2 and x.shape[1]==17
    denom=x[:,0:1]
    starts=x[:,4:5]
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        vec=x[:,1:4]/denom
        adj=(x[:,5:]/starts).reshape(len(x),4,3)
        c,v=vec[:,0],vec[:,1:]
        d,g=adj[:,:,0],adj[:,:,1:]
        base=c[:,None]*v
        total=(c[:,None,None]+d[:,:,None])*(v[:,None,:]-g)
        # Keep the sign of extra cost, adverse differences are positive.
        delta=d[:,:,None]*v[:,None,:]-(c[:,None,None]+d[:,:,None])*g
    valid=(denom[:,0]>0)&(starts[:,0]>0)&np.isfinite(x).all(1)&(vec>0).all(1)&(d>=0).all(1)
    valid&=(total>0).all((1,2))&np.isfinite(total).all((1,2))&np.isfinite(base).all(1)
    return base,total,delta,valid


def contrast(a,b):
    assert b.shape==(len(a),22)
    old,arms,d,ok=costs(a)
    new,tests,e,ok2=costs(b[:,:17])
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        h=b[:,17:20]/b[:,:1]
        reverse=h[:,:1]*h[:,1:]
        row=np.concatenate([(new-old)[:,None],(tests[:,2]-arms[:,2])[:,None],
                            e,e-d,(new-reverse)[:,None],(reverse-old)[:,None]],axis=1)/old[:,None]
    valid=ok&ok2&(h>0).all(1)&(b[:,20:]>0).all(1)&np.isfinite(row).all((1,2))
    assert row.shape==(len(a),12,2)
    x=row[valid]
    np.testing.assert_allclose(x[:,1],x[:,0]+x[:,8],atol=1.e-11,rtol=1.e-10)
    np.testing.assert_allclose(x[:,0],x[:,10]+x[:,11],atol=1.e-11,rtol=1.e-10)
    return row,valid


def breakdown(v):
    base,total,d,ok=costs(v[None,:17])
    assert ok[0]
    b=v[1:4]/v[0]
    a=(v[5:17]/v[4]).reshape(4,3)
    plus=a[:,0:1]/b[0]
    saving=a[:,1:]/b[1:]
    ratio=(total[0]/base[0])-1.
    np.testing.assert_allclose(ratio,plus-(1+plus)*saving,atol=1.e-12)
    return dict(reference=int(v[0]),openings=int(v[4]),C=float(b[0]),V=b[1:].tolist(),J0=base[0].tolist(),
                D=a[:,0].tolist(),G=a[:,1:].tolist(),J=total[0].tolist(),relative=ratio.tolist(),
                D_over_C=plus[:,0].tolist(),G_over_V=saving.tolist())


def resample(x,rng,n):
    ans=np.zeros((n,x.shape[1]))
    for part in np.split(x,3,axis=0):
        weights=rng.multinomial(96,np.full(96,1/96.),size=n)
        ans+=weights@part
    return ans


def inference(left,right,reps=10000,seed=SEED):
    a,b=(np.asarray(x,dtype=np.float64) for x in (left,right))
    assert a.shape==(288,17) and b.shape==(288,22) and reps>1
    assert all(np.isfinite(t).all() and (t[:,[0,4]]>=0).all() for t in (a,b))
    x,y=a.sum(0),b.sum(0)
    observed,ok=contrast(x[None],y[None])
    base=dict(family=PAIRS,seed=seed,reps=reps)
    if not ok[0]:
        return dict(base,defined=False,reason='invalid total')
    theta=observed[0]
    gen=np.random.default_rng(seed)
    sim,valid=contrast(resample(a,gen,reps),resample(b,gen,reps))
    base.update(invalid=int((~valid).sum()),old=breakdown(x),new=breakdown(y),
                reverse=dict(mean=y[20]/y[0],effective=y[20]**2/y[21],factors=(y[17:20]/y[0]).tolist()))
    if not valid.all():
        return dict(base,defined=False,reason='invalid bootstrap')
    sd=sim.std(0,ddof=1)
    if (sd<=1.e-12).any() or not np.isfinite(sd).all():
        return dict(base,defined=False,reason='degenerate bootstrap')
    assert sd.size==PAIRS
    q=float(np.quantile(np.abs((sim-theta)/sd).max((1,2)),.95))
    rows={}
    flags={}
    for i,name in enumerate(NAMES):
        diff=rows[name]={}
        for j,m in enumerate(AXES):
            v,s=float(theta[i,j]),float(sd[i,j])
            one=np.quantile(sim[:,i,j],[.025,.975])
            diff[m]=dict(value=v,sd=s,joint=[v-q*s,v+q*s],single=one.tolist())
        lo,hi=diff['raw']['joint']
        a0,a1=diff['adam']['joint']
        flags[name]=('better' if hi<0 and a0<=0 else 'worse' if lo>0 and a1>=0 else
                     'conflicting' if hi<0 and a0>0 or lo>0 and a1<0 else 'uncertain')
    return dict(base,defined=True,critical=q,rows=rows,
                main={k:flags[k] for k in ('both16','within16','interaction16')})
