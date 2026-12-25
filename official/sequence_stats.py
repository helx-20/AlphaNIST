"""Same openers, multiple decision times. Paired resampling by two-rank block within collection."""
import numpy as np
from sequence_schedule import PLANS,POP,phases
from sequence_evidence import GROUPS,METRICS,compare

SEED=769392
REPS=10000


def pairs(arms):
    assert arms in (2,3)
    return [(i,j) for i in range(arms) for j in range(-1,i)]


def name(i,j):
    return PLANS[i]+'_minus_'+('none' if j<0 else PLANS[j])


def product(x):
    assert np.isfinite(x).all() and x.shape[-1] in (9,12)
    m=x.shape[-1]//3-1
    a=x[...,3:].reshape(*x.shape[:-1],m,3)
    c=x[...,0,None,None]
    v=x[...,1:3,None]
    d=a[...,None,:,0]
    g=a[...,1:].swapaxes(-1,-2)
    assert (c>0.).all() and (d>=0.).all()
    y=v*d-(c+d)*g
    out=np.stack([y[...,i] if j<0 else y[...,i]-y[...,j] for i,j in pairs(m)],-1)
    return (c*v)[...,0],out


def summarize(a,reps=REPS,seed=SEED):
    assert a.shape[:2]==(3,128)
    m=a.shape[-1]//3-1
    center=a.mean((0,1))
    sample=[center[None]]
    rng=np.random.default_rng(seed)
    for j in range(0,reps,250):
        times=rng.multinomial(128,np.full(128,1/128.),size=(min(250,reps-j),3))
        sample.append(np.einsum('nki,kij->nj',times.astype(float),a,optimize=True)/384.)
    # Remove one block at a time, retaining the same weights across collection groups.
    drop=center+(a.mean(1,keepdims=True)-a).reshape(384,-1)/(3*127)
    nc,nu=product(np.concatenate(sample))
    lc,lu=product(drop)
    out={}
    for j,metric in enumerate(METRICS):
        den=nc[:,j]
        vals=nu[:,j]
        stats={}
        q=out[metric]=dict(invalid=int((den[1:]<=0.).sum()),base=float(den[0]),
                          differences=stats,defined=False,critical=None,passed=None,worse=None)
        for k,(i,b) in enumerate(pairs(m)):
            r=stats[name(i,b)]=dict(numerator=float(vals[0,k]))
            if den[0]>0.:
                r['value']=float(vals[0,k]/den[0])
            if lc[:,j].min()>0.:
                sub=lu[:,j,k]/lc[:,j]
                r['deletion']=[float(sub.min()),float(sub.max())]
        if den.min()<=0:
            continue
        z=vals/den[:,None]
        sd=z[1:].std(0,ddof=1)
        q['degenerate']=(sd<=1.e-14).tolist()
        if any(q['degenerate']) or not np.isfinite(z).all():
            continue
        peak=np.max(np.abs(z[1:]-z[0])/sd,axis=1)
        mult=float(np.quantile(peak,.95))
        q.update(defined=True,critical=mult)
        for k,label in enumerate(stats):
            p=float(z[0,k])
            h=float(sd[k]*mult)
            stats[label].update(sd=float(sd[k]),single=np.quantile(z[1:,k],[.025,.975]).tolist(),joint=[p-h,p+h])
        def related(i):
            return [row['joint'] for lab,row in stats.items() if lab.startswith(PLANS[i]+'_minus_')]
        q['passed']=[PLANS[i] for i in range(1,m) if all(v[1]<0. for v in related(i))]
        q['worse']=[PLANS[i] for i in range(1,m) if any(v[0]>0. for v in related(i))]
    allowed=None
    if out['raw']['defined'] and out['adam']['defined']:
        allowed=[x for x in out['raw']['passed'] if x not in out['adam']['worse']]
    return dict(reps=reps,seed=seed,means=center.tolist(),family=len(pairs(m)),scales=out,viable=allowed)


def attribute(avg,left,right,delta):
    """Per-opener D, G_raw, G_scaled differences. Sum all parts to get the paired contrast."""
    center=avg[3:].reshape(-1,3)
    mid=.5*(center[left]+(center[right] if right>=0 else 0.))
    c=avg[0]
    v=avg[1:3]
    u=(v-mid[1:])*delta[...,:1]-(c+mid[0])*delta[...,1:]
    nc,nu=product(avg)
    col=pairs(len(center)).index((left,right))
    np.testing.assert_allclose(u.sum(0),nu[:,col],atol=1.e-8,rtol=1.e-9)
    return {label:(u[:,i]/nc[i]).tolist() if nc[i]>0 else None for i,label in enumerate(METRICS)}


def aggregate(units,early):
    """Reconcile age and task partitions, then compare sources on each paired board."""
    den=POP*len(units)
    m=3 if early else 2
    root=np.stack([x['base'] for x in units]).mean(0)
    data={k:np.concatenate([d[k] for d in units]) for k in units[0] if k!='base'}
    use=data['use']
    assert use.shape==(len(data['vec']),m)
    def add(mask):
        y=data['end'][mask]!=0
        return dict(n=int(mask.sum()),y=np.bincount(y.sum(1),minlength=3).tolist(),
                    w=float(data['weight'][mask].sum()),real=data['vec'][mask].sum(0).tolist(),
                    pred=data['pred'][mask].sum(0).tolist())
    groups={}
    for j,p in enumerate(PLANS[:m]):
        mask=use[:,j]
        allrows=add(mask)
        allrows['by_age']=[add(mask&(data['age']==age)) for age in phases(early)]
        allrows['by_task']=[add(mask&(data['task']==k)) for k in range(5)]
        for key in ('by_age','by_task'):
            assert sum(q['n'] for q in allrows[key])==allrows['n']
            np.testing.assert_allclose(np.sum([q['real'] for q in allrows[key]],0),allrows['real'],rtol=2.e-10,atol=1.e-7)
        groups[p]=allrows
    total=np.array([p['real'] for p in groups.values()])
    mean=np.r_[root,total.ravel()/den]
    diffs={}
    for i,j in pairs(m):
        change=diffs[name(i,j)]={}
        for key in ('by_age','by_task'):
            a=np.asarray([[s['real'] for s in p[key]] for p in groups.values()])
            x=(a[i]-(a[j] if j>=0 else 0.))/den
            change[key]=attribute(mean,i,j,x)
        if j>=0:
            z=np.stack([compare(d,i,j) for d in units]).sum(0)
            np.testing.assert_array_equal(z[0,2:5],z[0,5:8])
            for h,k in enumerate((i,j)):
                assert int(z[:,h].sum())==groups[PLANS[k]]['n']
                np.testing.assert_allclose(z[:,2+3*h:5+3*h].sum(0),total[k],rtol=2.e-10,atol=1.e-7)
            change['movement']=z.tolist()
            change['by_group']=attribute(mean,i,j,(z[:,2:5]-z[:,5:8])/den)
    return dict(openings=den,union=len(use),overlap=(use.astype(int).T@use.astype(int)).tolist(),
                groups=list(GROUPS),mean=mean.tolist(),schedules=groups,changes=diffs)
