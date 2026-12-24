"""Preselected comparison of positive surplus vs learned ratio; shared trajectory contrasts."""
import numpy as np
from expand_stats import joint,REPS,SEED,TIMES,METHODS
from cycle_rule import POP,REF

ARMS=('ratio24','ratio48','price24')
NAMES=('price24','price24_ratio24','price24_ratio48')
BINS=('common','ratio_only','price_only')


def estimate(x):
    # reference cost, reference variances, then costs and gains for ratio24, ratio48, price24
    assert x.shape[-1]==12 and np.isfinite(x).all()
    c=x[...,:1,None]
    v=x[...,1:3,None]
    d=x[...,None,3:6]
    g=x[...,6:].reshape(*x.shape[:-1],2,3)
    assert (c>0).all() and (d>=0).all()
    assert (d[...,1]>=d[...,0]).all()
    num=v*d-(c+d)*g
    diff=num[...,2:]-num[...,:2]
    mat=np.concatenate((num[...,2:],diff),-1)
    direct=(v-g[...,:2])*(d[...,2:]-d[...,:2])-(c+d[...,2:])*(g[...,2:]-g[...,:2])
    np.testing.assert_allclose(diff,direct,rtol=1.e-9,atol=1.e-10)
    return c*v,mat


def infer(cube):
    # Paired draw IDs are exactly the same as in the capacity analysis.
    from expand_stats import draw
    a,b=draw(cube)
    denom,num=estimate(a)
    scale,y=estimate(b)
    invalid=int((scale<=0).sum())
    info=dict(averages=a.tolist(),replicates=REPS,seed=SEED,invalid=invalid,
              numerator=num.tolist(),denominator=denom.tolist())
    if invalid or (denom<=0).any():
        return dict(**info,defined=False)
    p=num/denom
    z=y/scale
    assert p.shape==(5,2,3) and z.shape==(REPS,5,2,3)
    area,mult,flag=joint(p,z)
    std=z.std(axis=0,ddof=1)
    lower,upper=np.percentile(z,[2.5,97.5],axis=0)
    rows={}
    for i,age in enumerate(TIMES):
        rows[age]={}
        for j,kind in enumerate(METHODS):
            group=rows[age][kind]={}
            for k,key in enumerate(NAMES):
                row=group[key]=dict(value=p[i,j,k],constant=bool(flag[i,j,k]),sd=std[i,j,k])
                if not row['constant']:
                    row.update(joint=area[i,j,k].tolist(),single=[lower[i,j,k],upper[i,j,k]])
    verdict=None if flag[-1,0,1] else bool(upper[-1,0,1]<0)
    return dict(**info,defined=True,critical=mult,rows=rows,primary='price24_ratio24',
                passed=verdict,family=int(p.size))


def reconcile(details,membership):
    # Task, average duration, raw gain, diagonal gain, failures, safety, timeout.
    x=np.asarray(details,float)
    u=np.asarray(membership)
    assert u.dtype==bool and u.shape==(len(x),3) and x.shape==(len(u),7)
    assert np.isfinite(x).all() and np.isin(x[:,0],np.arange(5)).all()
    assert np.isin(x[:,4],[0,1,2]).all() and np.array_equal(x[:,5]+x[:,6],x[:,4])
    assert not (u[:,0]&~u[:,1]).any()
    def part(mask):
        a=x[mask]
        return dict(n=len(a),d=float(a[:,1].sum()),raw=float(a[:,2].sum()),linear=float(a[:,3].sum()),
                    safety=int(a[:,5].sum()),timeout=int(a[:,6].sum()))
    def table(mask):
        return dict(**part(mask),tasks=[part(mask&(x[:,0]==t)) for t in range(5)],
                    end=[part(mask&(x[:,4]==t)) for t in range(3)])
    totals={k:table(u[:,j]) for j,k in enumerate(ARMS)}
    overlap={}
    q=u[:,2]
    for j,k in enumerate(ARMS[:2]):
        b=u[:,j]
        states=[b&q,b&~q,q&~b]
        overlap[k]={s:table(mask) for s,mask in zip(BINS,states,strict=True)}
        for split in [np.ones(len(x),bool)]+[x[:,0]==t for t in range(5)]+[x[:,4]==t for t in range(3)]:
            r,p,common,a,c=[part(split&mask) for mask in (b,q,*states)]
            for field in r:
                np.testing.assert_allclose([r[field],p[field],p[field]-r[field]],
                                           [a[field]+common[field],c[field]+common[field],c[field]-a[field]],
                                           atol=1.e-6,rtol=1.e-9)
    return dict(groups=totals,overlap=overlap)


def age_rows(a,key,pilot):
    # The four pilot blocks start at 8910 (96,128,32,64); formal runs start at 8000 and 8128.
    start=8910 if pilot else 8000
    return a if key=='all' else a[(TIMES.index(key)-start)%4::4]


def finish(bytime,measure,pilot):
    a=np.array(measure,dtype=float)
    assert a.shape==((4,12) if pilot else (256,12)) and np.isfinite(a).all()
    tables={}
    for k in TIMES:
        parts=[part for name,items in bytime.items() if k in (name,'all') for part in items]
        info=tables[k]=reconcile(*(np.concatenate(g) for g in zip(*parts,strict=True)))
        rows=age_rows(a,k,pilot)
        assert len(rows)*2==len(parts)
        desc=info['groups']
        for j,f in enumerate(['d','raw','linear']):
            np.testing.assert_allclose([desc[m][f] for m in ARMS],rows.mean(0)[3+j*3:6+j*3]*(POP*len(parts)),
                                       rtol=1.e-9,atol=1.e-6)
    stats=None if pilot else infer(a.reshape(2,32,4,12).transpose(0,2,1,3))
    return dict(measure=a.tolist(),by_age=tables,stats=stats)
