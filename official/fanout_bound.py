"""Single-decision allocation on a shared budget, in units per original opening."""
import itertools
import numpy as np

CUTS=(0.,.01,.05,.20,.50,1.)
SEED=76251225
REPS=5000


def memberships(key,take):
    """Fractional mass through a tie; never use random-nominee order to break ties."""
    a=np.sort(key)
    assert a.ndim==1 and len(a) and np.isfinite(a).all()
    left=np.searchsorted(a,take,'left')
    right=np.searchsorted(a,take,'right')
    assert (right>left).all()
    x=(len(a)*np.asarray(CUTS)[None,:]-(len(a)-right)[:,None])/(right-left)[:,None]
    y=np.diff(x.clip(0.,1.),axis=1)
    assert (y>=0.).all() and np.allclose(y.sum(1),1.)
    return y


def evaluate(c,v,d,u,n):
    """u is conditional variance, twice the weighted gain from a binary split."""
    steps=np.sum(d*(n-1.),axis=-1)
    gain=np.sum(u*(1.-1./n),axis=-1)
    return steps/c,gain/v,1.-(1.+steps/c)*(1.-gain/v)


def point(c,v,d,u,n):
    a,b,z=evaluate(c,v,d,u,n)
    return dict(cost=float(a),saved=float(b),net=float(z))


def relaxation(c,v,d,u,mass):
    """Water level from a sorted prefix; check the Cauchy bound and KKT conditions."""
    assert c>0. and v>0. and d.shape==u.shape==mass.shape and d.ndim==1 and len(d)
    assert all(np.isfinite(a).all() for a in (c,v,d,u,mass)) and (mass>=0).all()
    out=dict(cost=float(d.sum()/c),variable=float(u.sum()/v),feasible=False,
             all_two=point(c,v,d,u,np.asarray(2.)))
    if d.sum()>=c or u.sum()>=v or (u<0).any() or (d<=0).any():
        return out
    r=u/d
    order=np.argsort(-r,kind='stable')
    b=c-np.r_[0.,np.cumsum(d[order])]
    z=v-np.r_[0.,np.cumsum(u[order])]
    assert b.min()>0 and z.min()>0
    rate=z/b
    k=int(np.flatnonzero(np.r_[r[order],-np.inf]<=rate)[0])
    lam=rate[k]
    n=np.maximum(1.,np.sqrt(r/lam))
    assert (r[order[k:]]<=lam*(1.+1.e-10)).all() and (r[order[:k]]>=lam*(1.-1.e-10)).all()
    optimum=point(c,v,d,u,n)
    expected=1.-(np.sqrt(b[k]*z[k])+np.sqrt(d[order[:k]]*u[order[:k]]).sum())**2/(c*v)
    np.testing.assert_allclose(expected,optimum['net'],atol=1.e-10,rtol=1.e-9)
    assert optimum['net']>=max(0.,out['all_two']['net'])-1.e-10
    out.update(feasible=True,threshold=float(lam),best=optimum,
               divided=float(mass[n>1.+1.e-10].sum()),extra=float(mass@(n-1.)),
               peak=float(n.max()),multi=float(mass[n>=3.].sum()))
    if len(d)==5:
        out['lanes']=n.tolist()
    return out


def parse(x):
    x=np.asarray(x)
    assert x.shape[-1]==17 and np.isfinite(x).all()
    c,v=x[...,0],x[...,1]
    mass,d,u=np.moveaxis(x[...,2:].reshape(x.shape[:-1]+(5,3)),-1,0)
    assert (c>0).all() and (v>0).all() and (mass>=0).all() and (d>=0).all()
    return c,v,d,u,mass


def integer(x,limit):
    c,v,d,u,p=parse(x)
    assert limit in (2,4)
    n=np.asarray(list(itertools.product(range(1,limit+1),repeat=5)),dtype=float)
    a,b,z=evaluate(c,v,d,u,n)
    if (p<=0).any() or (b>=1.).any():
        return None
    b=int(np.argmax(z))
    return dict(lanes=n[b].astype(int).tolist(),**point(c,v,d,u,n[b]))


def combine(parts,rng,rep):
    """Paired card batches. Resample inside each collection and time half."""
    out=np.zeros((rep+1,17))
    count=0
    for part in parts:
        x=np.asarray(part)
        assert x.shape==(len(x),17) and len(x)>1
        count+=len(x)
        out[0]+=x.sum(0)
        out[1:]+=rng.multinomial(len(x),np.full(len(x),1./len(x)),size=rep)@x
    return out/count


def intervals(a):
    assert a.ndim==1 and np.isfinite(a).all()
    return dict(net=float(a[0]),single=np.quantile(a[1:],[.025,.975]).tolist())


def joint(z):
    if not z:
        return {},None
    a=np.stack(list(z.values()),1)
    assert np.isfinite(a).all()
    se=np.std(a[1:],0,ddof=1)
    ok=se>1.e-14
    k=float(np.quantile(np.max(np.abs(a[1:,ok]-a[0,ok])/se[ok],1),.95)) if ok.any() else None
    out={}
    for i,(key,r) in enumerate(z.items()):
        h=k*se[i] if ok[i] else None
        out[key]=dict(**intervals(r),sd=float(se[i]),
                      joint=[r[0]-h,r[0]+h] if ok[i] else None)
    return out,k


def analyze(groups,rep=REPS):
    out={}
    records={}
    rng=np.random.default_rng(SEED)
    for age,sources in sorted(groups.items()):
        train=[]
        hold=[]
        for x in sources:
            assert len(x)%2==0
            a,b=np.split(np.asarray(x),2,axis=0)
            train.append(a)
            hold.append(b)
        fit=np.vstack(train).mean(0)
        check=combine(hold,rng,rep)
        allrows=combine(train+hold,rng,rep)
        c,v,d,u,p=parse(allrows[0])
        res=dict(batches=[len(x) for x in sources],cost=float(c),variance=float(v),alive=float(p.sum()),bins=np.c_[p,d,u].tolist(),
                 grouped=relaxation(c,v,d,u,p),fit=fit.tolist(),hold=check[0].tolist())
        res['all_two']=intervals(evaluate(*parse(allrows)[:4],np.asarray(2.))[2])
        for limit,name in [(2,'two'),(4,'four')]:
            ins=integer(fit,limit)
            res[name]=ins
            if ins is not None:
                n=np.asarray(ins['lanes'],float)
                res[name]['validation']=point(*parse(check[0])[:4],n)
                records[f'{age}_{name}']=evaluate(*parse(check)[:4],n)[2]
        if all(res[k] is not None for k in ('two','four')):
            records[f'{age}_gain']=records[f'{age}_four']-records[f'{age}_two']
        out[str(age)]=res
    stats,q=joint(records)
    return dict(ages=out,reps=rep,seed=SEED,family=len(stats),critical=q,contrasts=stats)
