"""Paired, stratified estimates. Inner products are never averaged across hardware strata."""
import numpy as np
from shuffle_moment import momentum


ARMS=('control','head','price')
METRICS=('full','first','group','group_policy','motion','within','between')
PAIRS=((1,0),(2,0),(2,1))
REPS=10000
SEED=7624125


def resamples(reps,strata,n,seed):
    # Each stratum is sampled independently. A single draw is shared across all arms and metrics.
    assert strata>=1 and n>1 and reps>0
    rng=np.random.default_rng(seed)
    return rng.multinomial(n,np.full(n,1./n),size=(reps,strata)).astype(float)/n


def raw(gram,w,unbiased):
    """(strata, arm, batch, arm, batch) inner products, plus a paired squared shift."""
    t,a,n,b,k=gram.shape
    assert n==k and n>1 and a==b==3 and w.ndim==3 and w.shape[1:]==(t,n)
    assert np.isfinite(gram).all() and np.isfinite(w).all() and (w>=0.).all()
    np.testing.assert_allclose(w.sum(2),1.,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(gram,gram.transpose(0,3,4,1,2),atol=1.e-14,rtol=1.e-9)
    m=len(w)
    var=np.zeros((m,3))
    bias=np.zeros_like(var)
    for j in range(t):
        p=w[:,j,:]
        g=gram[j]
        for l in range(3):
            u=g[l,:,l,:]
            mu=((p@u)*p).sum(axis=1)
            spread=p@np.diag(u)-mu
            var[:,l]+=spread*(n/(n-1) if unbiased else 1.)
            if l:
                d=u+g[0,:,0,:]-g[0,:,l,:]-g[l,:,0,:]
                center=((p@d)*p).sum(axis=1)
                shift=center-(p@np.diag(d)-center)/(n-1) if unbiased else center
                bias[:,l]+=shift
    return var/t,bias/t


def evaluate(grads,motions,extra,w,unbiased=False):
    t,a,n=grads.shape[:3]
    assert motions.shape==grads.shape==(t,3,n,3,n)
    assert extra.shape==(t,3,n,3) and (extra>=0.).all() and np.isfinite(extra).all()
    vg,bg=raw(grads,w,unbiased)
    vy,by=raw(motions,w,unbiased)
    x=np.einsum('rtn,tank->kra',w,extra,optimize=True)/t
    s,s0,u=x
    total=vy+.5*u
    between=vy-.5*u
    full=vg+bg
    fields=dict(full=full,first=full+s,group=s,group_policy=s0,
                motion=total+by,within=u,between=between)
    assert tuple(fields)==METRICS
    baseline=np.stack([total[:,0] if k in ('within','between') else v[:,0] for k,v in fields.items()],1)
    vals=np.stack(list(fields.values()),axis=1)
    deltas=np.stack([vals[:,:,i]-vals[:,:,j] for i,j in PAIRS],axis=2)
    assert np.isfinite(baseline).all() and np.isfinite(deltas).all()
    ok=baseline>0.
    ratios=np.divide(deltas,baseline[...,None],out=np.zeros_like(deltas),where=ok[...,None])
    fields.update(full_variance=vg,full_shift=bg,mean_variance=vy,motion_shift=by,total=total)
    return ratios,fields,ok


def analyze(grads,motions,extra,reps=REPS,seed=SEED):
    t,a,n=grads.shape[:3]
    assert t==2 and n>=2
    fixed=np.full((1,t,n),1./n)
    x,v,a=evaluate(grads,motions,extra,fixed,True)
    center,_,b=evaluate(grads,motions,extra,fixed)
    draws,_,ok=evaluate(grads,motions,extra,resamples(reps,t,n,seed))
    point=x[0]
    center=center[0]
    sigma=draws.std(axis=0,ddof=1)
    assert np.isfinite(sigma).all()
    good=bool(a.all() and b.all() and ok.all() and (sigma>0.).all())
    result=dict(strata=t,size=n,reps=reps,seed=seed,valid=good,
                details={k:dict(zip(ARMS,y[0].tolist())) for k,y in v.items()},
                valid_draws=ok.all(axis=1).sum().item(),
                coefficients=momentum(),critical=None,estimates={},passes=[])
    if not good:
        result['denominator']=bool(a.all() and b.all() and ok.all())
        result['flat']=[list(map(int,row)) for row in np.argwhere(sigma<=0.)]
        return result
    max_t=np.max(np.abs((draws-center)/sigma),axis=(1,2))
    c=float(np.quantile(max_t,.95))
    assert np.isfinite(c) and c>0
    result['critical']=c
    for m,key in enumerate(METRICS):
        rows={}
        for k,(i,j) in enumerate(PAIRS):
            tag=ARMS[i]+'_'+ARMS[j]
            q=point[m,k]
            sd=sigma[m,k]
            joint=[float(q-c*sd),float(q+c*sd)]
            rows[tag]=dict(value=float(q),center=float(center[m,k]),sd=float(sd),joint=joint)
            if key=='full' and j==0 and joint[1]<0.:
                result['passes'].append(ARMS[i])
        result['estimates'][key]=rows
    return result
