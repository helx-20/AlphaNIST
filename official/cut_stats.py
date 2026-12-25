"""Preregistered joint intervals for direct transport and stopping at each PPO update."""
import numpy as np
from proposal_interaction import costs,resample,LIMITS,AXES

DIRECT=tuple([f'vs_{b}_{n}' for b in ('ten','risk') for n in (0,16,32)]
             +[f'within_{n}' for n in LIMITS]
             +[f'interact_{b}_{n}' for b in ('ten','risk') for n in (16,32)]
             +[f'uniform_{n}' for n in (16,32)])
SHORT=tuple(f'{n}_{k}_{b}' for n in (16,32) for k in (1,2,3) for b in ('full','none'))
DSEED,SSEED=8025125,8025126


def direct(old,ten,slot):
    """slot adds the unsplit uniform estimate from the same starts at columns 17:20."""
    assert len(old)==len(ten)==len(slot) and slot.shape[1]==20
    a,A,da,oa=costs(old)
    b,B,db,ob=costs(ten)
    c,C,dc,oc=costs(slot[:,:17])
    use=slice(2,4)
    assert LIMITS[use]==(16,32)
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        u=slot[:,17:]/slot[:,:1]
        base=u[:,:1]*u[:,1:]
        v=np.concatenate([(c-b)[:,None],C[:,use]-B[:,use],
                          (c-a)[:,None],C[:,use]-A[:,use],dc,
                          dc[:,use]-db[:,use],dc[:,use]-da[:,use]],axis=1)
        out=np.concatenate([v/a[:,None],C[:,use]/base[:,None]-1.],axis=1)
    ok=oa&ob&oc&(u>0).all(1)&np.isfinite(base).all(1)&(base>0).all(1)&np.isfinite(out).all((1,2))
    assert out.shape==(len(a),len(DIRECT),2)
    for i in (0,3):
        x=out[ok]
        np.testing.assert_allclose(x[:,i+1:i+3],x[:,i:i+1]+x[:,10+2*(i//3):12+2*(i//3)],atol=1.e-11)
    return out,ok


def short(old,z):
    """Subtract remaining variance, preserving the covariance with the earlier part."""
    assert z.shape==(len(old),35)
    a,_,_,oa=costs(old)
    c,C,_,oc=costs(z[:,:17])
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        x=z[:,17:].reshape(-1,2,3,3)/z[:,4,None,None,None]
        v=z[:,1:4]/z[:,:1]
        d,g=x[...,0],x[...,1:]
        j=(v[:,None,None,:1]+d[...,None])*(v[:,None,None,1:]-g)
        h=np.stack((j-C[:,2:,None,:],j-c[:,None,None,:]),axis=-2)
        out=h.reshape(len(z),len(SHORT),2)/a[:,None]
    ok=oa&oc&(d>=0.).all((1,2))&np.isfinite(j).all((1,2,3))&(j>0).all((1,2,3))&np.isfinite(out).all((1,2))
    assert ((np.diff(d[ok],axis=2)>=-1.e-10)).all()
    assert (d[ok,:,-1]<=z[ok,11:17:3]/z[ok,4,None]+1.e-10).all()
    return out,ok


def audit(*groups):
    for x in groups:
        assert x.ndim==2 and x.shape[0]==288 and np.isfinite(x).all()
        base=x[:,[0,4]]
        assert (base>=0).all() and (base==np.floor(base)).all()


def family(fn,names,groups,seed,reps=10000):
    assert len(names)*2 in (24,32) and reps>=2
    audit(*groups)
    gen=np.random.default_rng(seed)
    report=dict(seed=seed,reps=reps,family=2*len(names),valid=False,passed=[])
    vals,ok=fn(*(a.sum(0,keepdims=True) for a in groups))
    if not ok.all():
        return dict(report,reason='invalid totals')
    draws,good=fn(*(resample(a,gen,reps) for a in groups))
    if not good.all():
        return dict(report,reason='invalid draw',invalid=int((~good).sum()))
    y=vals[0]
    s=draws.std(0,ddof=1)
    if not np.isfinite(s).all() or (s<=1.e-12).any():
        return dict(report,reason='degenerate')
    q=float(np.quantile(np.abs((draws-y)/s).max((1,2)),.95))
    report.update(critical=q,valid=True,invalid=0,rows={})
    for i,k in enumerate(names):
        row=report['rows'][k]={}
        for j,axis in enumerate(AXES):
            t,sd=float(y[i,j]),float(s[i,j])
            row[axis]=dict(value=t,sd=sd,joint=[t-q*sd,t+q*sd])
        row['better']=row['raw']['joint'][1]<0. and row['adam']['joint'][0]<=0.
    if fn is direct:
        decisions={str(k):[f'vs_{v}_{k}' for v in ('ten','risk')] for k in (0,16,32)}
    else:
        assert fn is short
        decisions={f'{k}_{e}':[f'{k}_{e}_{v}' for v in ('full','none')] for k in (16,32) for e in (1,2,3)}
    report['passed']=[k for k,cmp in decisions.items() if all(report['rows'][i]['better'] for i in cmp)]
    return report


def compare(old,ten,slot,uniform,edge,reps=10000):
    a,b,c,u,v=map(lambda x:np.asarray(x,dtype=np.float64),(old,ten,slot,uniform,edge))
    assert a.shape==b.shape==c.shape==(288,17) and u.shape==(288,3) and v.shape==(288,18)
    return dict(direct=family(direct,DIRECT,(a,b,np.column_stack((c,u))),DSEED,reps),
                short=family(short,SHORT,(a,np.column_stack((c,v))),SSEED,reps))
