"""Direct paired contrasts on continuing cohorts. Never average per-block ratios."""
import numpy as np
from stream_order import arms
from stream_evidence import METRICS,GROUPS,AGES,compare,vector

SEED=7620124
REPS=10000
PAIRS=((0,-1),(1,-1),(2,-1),(3,-1),(1,0),(2,0),(3,0),(2,1))


def tag(method,a,b):
    return method[a]+'_minus_'+('none' if b<0 else method[b])


def normalize(x):
    """Columns store raw counts, totals and costs. Divide after summing every pair of cards."""
    assert x.shape[-1]==17 and np.isfinite(x).all()
    assert (x[...,0]>0).all() and (x[...,4]>0).all()
    return np.concatenate((x[...,1:4]/x[...,0:1],x[...,5:]/x[...,4:5]),axis=-1)


def product(y,pairs=PAIRS,interaction=False):
    assert y.shape[-1]==15 and np.isfinite(y).all()
    a=y[...,3:].reshape(*y.shape[:-1],4,3)
    c=y[...,0,None,None]
    v=y[...,1:3,None]
    d=a[...,None,:,0]
    g=a[...,1:].swapaxes(-1,-2)
    assert (c>0.).all() and (d>=0.).all()
    diff=v*d-(c+d)*g
    effects=[diff[...,i] if j<0 else diff[...,i]-diff[...,j] for i,j in pairs]
    if interaction:
        effects.append((diff[...,3]-diff[...,2])-(diff[...,1]-diff[...,0]))
    changes=np.stack(effects,-1)
    return (c*v)[...,0],changes


def summarize(a,early,reps=REPS,seed=SEED,layout=None,*,cap_ref=None):
    assert a.shape==(3,96,17)
    names,pairs=(arms(early),PAIRS) if layout is None else layout
    keys=[tag(names,*p) for p in pairs]
    interaction=layout is not None and cap_ref is None
    candidates=(1,2,3)
    if cap_ref is not None:
        assert layout is not None and cap_ref in range(4)
        candidates=tuple(i for i in range(4) if i!=cap_ref)
        assert all((i,j) in pairs for i in candidates for j in (-1,cap_ref))
    if interaction:
        keys.append('interaction')
    assert len(keys)==len(set(keys))
    rng=np.random.default_rng(seed)
    # Identical multinomial indices for candidate counts, reference totals, both scales and all arms.
    means=[a.sum((0,1))[None]]
    for i in range(0,reps,250):
        w=rng.multinomial(96,np.full(96,1/96.),size=(min(250,reps-i),3))
        means.append(np.einsum('bki,kij->bj',w.astype(float),a,optimize=True))
    x=np.concatenate(means)
    invalid=int(((x[:,0]<=0)|(x[:,4]<=0)).sum())
    out=dict(reps=reps,seed=seed,invalid=invalid,family=len(keys),scales={},viable=None)
    if invalid:
        return out
    avg=normalize(x)
    out['mean']=avg[0].tolist()
    den,change=product(avg,pairs,interaction)
    drop=x[0]+(a.mean(1,keepdims=True)-a).reshape(-1,17)*96./95.
    dd,du=product(normalize(drop),pairs,interaction)
    for k,metric in enumerate(METRICS):
        ref=den[:,k]
        u=change[:,k]
        diffs={}
        row=out['scales'][metric]=dict(defined=False,base=float(ref[0]),differences=diffs,
                         invalid=int((ref[1:]<=0).sum()),passed=None,worse=None,critical=None)
        for col,key in enumerate(keys):
            d=diffs[key]=dict(numerator=float(u[0,col]))
            if ref[0]>0:
                d['value']=float(u[0,col]/ref[0])
            if dd[:,k].min()>0:
                alt=du[:,k,col]/dd[:,k]
                d['deletion']=[float(alt.min()),float(alt.max())]
        if ref.min()<=0:
            continue
        vals=u/ref[:,None]
        se=vals[1:].std(0,ddof=1)
        row['degenerate']=(se<=1.e-14).tolist()
        if any(row['degenerate']) or not np.isfinite(vals).all():
            continue
        crit=float(np.quantile(np.max(np.abs(vals[1:]-vals[0])/se,axis=1),.95))
        row.update(defined=True,critical=crit)
        for col,key in enumerate(diffs):
            value=float(vals[0,col])
            h=float(crit*se[col])
            diffs[key].update(joint=[value-h,value+h],sd=float(se[col]),
                              single=np.quantile(vals[1:,col],[.025,.975]).tolist())
        def intervals(i):
            if cap_ref is not None:
                return [diffs[tag(names,i,q)]['joint'] for q in (-1,cap_ref)]
            return [diffs[tag(names,p,q)]['joint'] for p,q in pairs if p==i and (not interaction or q in (-1,0))]
        row['passed']=[names[i] for i in candidates if all(d[1]<0 for d in intervals(i))]
        row['worse']=[names[i] for i in candidates if any(d[0]>0 for d in intervals(i))]
    raw,adam=[out['scales'][m] for m in METRICS]
    if raw['defined'] and adam['defined']:
        out['viable']=[z for z in raw['passed'] if z not in adam['worse']]
    return out


def attribute(y,i,j,parts):
    c=y[0]
    v=y[1:3]
    x=y[3:].reshape(4,3)
    mid=(x[i]+(x[j] if j>=0 else 0.))*.5
    z=(v-mid[1:])*parts[:,:1]-(c+mid[0])*parts[:,1:]
    den,total=product(y)
    np.testing.assert_allclose(z.sum(0),total[:,PAIRS.index((i,j))],rtol=2.e-9,atol=1.e-8)
    return {m:(z[:,k]/den[k]).tolist() if den[k]>0 else None for k,m in enumerate(METRICS)}


def aggregate(units,early):
    names=arms(early)
    x=np.stack([vector(t) for t in units]).sum(0)
    y=normalize(x)
    q=sum(t['quota'] for t in units)
    cols=['id','task','use','age','vec','steps','weight','pred']
    data={key:np.concatenate([t[key] for t in units]) for key in cols}
    use=data['use']
    assert use.shape==(len(data['vec']),4) and use.any(1).all()
    assert np.isin(data['task'],np.arange(5)).all()
    total=x[5:].reshape(4,3)
    def desc(mask):
        return dict(n=int(mask.sum()),w=float(data['weight'][mask].sum()),steps=data['steps'][mask].sum(0).tolist(),
                    real=data['vec'][mask].sum(0).tolist(),pred=data['pred'][mask].sum(0).tolist())
    d={}
    for j,name in enumerate(names):
        mask=use[:,j]
        a=d[name]=desc(mask)
        a['empty']=q-a['n']
        assert a['empty']>=0
        a['by_age']=[desc(mask&(data['age']>=lo)&(data['age']<hi)) for lo,hi in zip(AGES,AGES[1:])]
        a['by_task']=[desc(mask&(data['task']==i)) for i in range(5)]
        np.testing.assert_allclose(total[j],a['real'],rtol=1.e-10,atol=1.e-7)
        for k in ('by_age','by_task'):
            assert sum(r['n'] for r in a[k])==a['n']
            np.testing.assert_allclose(np.sum([r['real'] for r in a[k]],0),total[j],rtol=1.e-10,atol=1.e-7)
    changes={}
    for i,j in PAIRS:
        entry=changes[tag(names,i,j)]={}
        for k in ('by_age','by_task'):
            z=np.asarray([[r['real'] for r in d[m][k]] for m in names])
            entry[k]=attribute(y,i,j,(z[i]-(z[j] if j>=0 else 0.))/x[4])
        if j>=0:
            a=np.stack([compare(t,i,j) for t in units]).sum(0)
            np.testing.assert_array_equal(a[0,2:5],a[0,5:8])
            for block,z in enumerate((i,j)):
                assert a[:,block].sum()==d[names[z]]['n']
                np.testing.assert_allclose(a[:,2+3*block:5+3*block].sum(0),total[z],rtol=1.e-9,atol=1.e-6)
            entry['movement']=a.tolist()
            entry['by_group']=attribute(y,i,j,(a[:,2:5]-a[:,5:8])/x[4])
    return dict(reference=int(x[0]),openings=int(x[4]),union=len(use),quota=q,mean=y.tolist(),
                overlap=(use.astype(int).T@use.astype(int)).tolist(),groups=list(GROUPS),
                ages=list(AGES),schedules=d,changes=changes)
