"""Same-step product and joint uncertainty for the registered, held-out boundary rules."""
import numpy as np
from boundary_rule import continuation,tail_risk,place,TYPES

ARMS=('A','B','C','D','E','F')
KEYS=('B-A','C-A','D-A','E-A','F-A','E-B','E-C','E-D','E-F','E-uniform')
AXES=('raw','adam')
SEED=7625381
REPS=10000


def account(rows):
    z=np.asarray(rows,dtype=float)
    assert z.ndim==2 and z.shape[1]==23 and np.isfinite(z).all()
    nr,nc=z[:,0:1],z[:,7:8]
    assert (nr>0.).all() and (nc>0.).all()
    base=z[:,1:4]/nr
    uniform=z[:,4:7]/nr
    zeros=np.zeros_like(base)
    only=z[:,8:11]/nc
    soft=z[:,11:14]/nr
    hard=z[:,14:17]/nr
    dense=z[:,17:20]/nc
    binary=z[:,20:23]/nc
    low=np.stack((zeros,zeros,soft,soft,soft,hard),1)
    high=np.stack((zeros,only,zeros,only,dense,binary),1)
    assert (low[:,:,0]>=0.).all() and (high[:,:,0]>=0.).all()
    now=base[:,None,:]+(low-high)*np.array([-1.,1.,1.])
    with np.errstate(all='ignore'):
        score=now[:,:,:1]*now[:,:,1:]
        j=uniform[:,:1]*uniform[:,1:]
        A,B,C,D,E,F=score.transpose(1,0,2)
        diff=np.stack((B-A,C-A,D-A,E-A,F-A,E-B,E-C,E-D,E-F),1)
        d=np.concatenate((diff/A[:,None,:],(E/j-1.)[:,None,:]),1)
    ok=(now>0).all((1,2))&(uniform>0).all(1)&np.isfinite(d).all((1,2))
    np.testing.assert_allclose(d[ok,3]-d[ok,0],d[ok,5],atol=1.e-12)
    np.testing.assert_allclose(d[ok,3]-d[ok,2],d[ok,7],atol=1.e-12)
    return d,ok,low,high,now,score,j


def bootstrap(x,reps=REPS):
    assert x.shape==(192,23)
    rng=np.random.default_rng(SEED)
    means=np.zeros((reps,23))
    for z in np.split(x,2):
        means+=rng.multinomial(96,np.full(96,1./96),size=reps)@z
    return means


def infer(x):
    a,valid,low,high,now,J,j=account(x.sum(0)[None,:])
    draws,ok,*_=account(bootstrap(x))
    state=dict(reps=REPS,seed=SEED,family=20,valid=bool(valid[0] and ok.all()),
               invalid=int((~ok).sum()),passed=False)
    if not state['valid']:
        return state
    mean=a[0]
    se=(draws-mean).std(0,ddof=1)
    degenerate=(se<=1.e-14)
    scale=np.where(degenerate,np.inf,se)
    critical=float(np.quantile((np.abs(draws-mean)/scale).max((1,2)),.95))
    bounds=np.stack((mean-critical*se,mean+critical*se),-1)
    intervals={k:{axis:dict(value=float(mean[h,t]),se=float(se[h,t]),
                             joint=(None if degenerate[h,t] else bounds[h,t].tolist()))
                  for t,axis in enumerate(AXES)} for h,k in enumerate(KEYS)}
    primary=[KEYS.index(k) for k in ('E-B','E-A','E-C')]
    passed=not degenerate[primary].any() and (bounds[primary,0,1]<0.).all() and (bounds[primary,1,0]<=0.).all()
    return dict(state,passed=bool(passed),critical=critical,degenerate=degenerate.tolist(),
                detail={k:dict(low=l.tolist(),high=h.tolist(),unit=u.tolist(),J=v.tolist())
                        for k,l,h,u,v in zip(ARMS,low[0],high[0],now[0],J[0],strict=True)},
                uniform=j[0].tolist(),differences=intervals)


def concentration(x):
    pos=np.maximum(x,0.)
    k=int(np.ceil(len(x)*.01))
    total=float(pos.sum())
    return dict(signed=float(x.sum()),total=total,count=len(x),nonzero=int((pos>0.).sum()),k=k,
                share=None if not total else float(np.sort(pos)[-k:].sum()/total))


def describe(rows,r,fit):
    """Top 1% uses the number of eligible low-score reference openings as its denominator."""
    h=np.concatenate([z['tail'] for z in rows])
    w=np.exp(np.concatenate([z['fit'][:,1] for z in rows]))
    assert len(r)==len(h)==len(w)>0
    age=np.digitize(r,[.25,.5,1.])
    price=np.array(fit['V'])/fit['C']
    assert (price>0.).all()
    bins=[]
    for k in range(4):
        keep=age==k
        dt,v,g=h[keep].sum(0)
        bins.append(dict(n=int(keep.sum()),steps=int(dt),
                         predicted=(None if not dt else float(np.average(r[keep],weights=h[keep,0]))),
                         actual=(None if not dt else (np.array([v,g])/price/dt).tolist())))
    impact={}
    for name,p in zip(TYPES,continuation(r).T,strict=True):
        step,raw,adam=tail_risk(h,p).T
        impact[name]=dict(saved=float(step.sum()),affected=int((p<1.).sum()),
                          expected=float((1.-p).sum()),multiplier=float((1./p).mean()),
                          ceiling=float((1./p).max()),weight_mean=float((w/p).mean()),weight_max=float((w/p).max()),
                          raw=concentration(raw),adam=concentration(adam))
    return dict(fitted_price=price.tolist(),bins=bins,impact=impact)


def summary(params,rows,fit,formal):
    assert len(rows)==(384 if formal else 8)
    flat,capacity,r=place(params,rows)
    x=flat.reshape(-1,2,23).sum(1)
    counts=np.array([[q['fresh'],q['high'],len(q['low']),len(q['pair']),min(q['fresh'],len(q['pair']))]
                    for q in rows],dtype=int)
    sums=counts.sum(0)
    assert np.isfinite(capacity).all() and (capacity>=0).all()
    np.testing.assert_allclose(capacity[:,:,0],capacity[:,:,1]+capacity[:,:,2],atol=1.e-10)
    assert (capacity[:,:,1]<=counts[:,3:4]-counts[:,4:]+1.e-9).all()
    # Keep the two ranks separate until after computing every same-card probability.
    out=dict(cards=counts.tolist(),capacity=capacity.tolist(),available=sums.tolist(),
             extra=capacity.sum(0).tolist(),reference=int(x[:,0].sum()),openings=int(x[:,7].sum()),
             ties=sum(int(q['tied']) for q in rows),measure=x.tolist(),profile=describe(rows,r,fit))
    if formal:
        out['stats']=infer(x)
    return out
