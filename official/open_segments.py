"""Disjoint eight-checkpoint trajectory summaries with aligned comparisons and bootstrap draws."""
import numpy as np

FIRST=69
METHODS=('plain','official')
LEVEL=('mean','ols','phase')
DIFF=('delta_mean','delta_ols','delta_phase','bridge')


def operator(z):
    """Columns from a single eight-point block. Slopes are per 1,000 updates."""
    assert z.shape[-1]==8 and np.isfinite(z).all()
    w=np.arange(8)-3.5
    diff=z[...,4:]-z[...,:4]
    return np.stack((z.mean(-1),z@w/42.,diff.mean(-1)/4),-1)


def combine(z):
    assert z.shape[-2:]==(2,8)
    lo,hi=operator(z[...,0,:]),operator(z[...,1,:])
    mid=operator(np.concatenate((z[...,0,4:],z[...,1,:4]),axis=-1))[...,2]
    changes=hi-lo
    np.testing.assert_allclose(changes[...,0]/8,(lo[...,2]+2*mid+hi[...,2])/4,atol=1e-12,rtol=0)
    return np.concatenate([changes,mid[...,None]],axis=-1)


def groups(end):
    assert set(end)==set(METHODS) and min(end.values())>=76
    assert all(type(k) is int and (k-FIRST+1)%8==0 for k in end.values())
    return {**end,'gap':min(end.values())}


def views(x,end):
    assert set(x)==set(METHODS)
    assert all(r.shape[-1]==end[m]-FIRST+1 for m,r in x.items())
    out={}
    for m,e in groups(end).items():
        stop=e-FIRST+1
        z=x[m] if m!='gap' else x['plain'][...,:stop]-x['official'][...,:stop]
        for n in range(8,stop+1,8):
            cur=z[...,n-8:n]
            results=operator(cur)
            fields=LEVEL
            if n>=16:
                both=np.stack([z[...,n-16:n-8],cur],-2)
                results=np.concatenate([results,combine(both)],-1)
                fields=LEVEL+DIFF
            for k,v in zip(fields,np.moveaxis(results,-1,0),strict=True):
                out[m,n+FIRST-1,k]=v
    return out


def stats(x,samples,end):
    """x and samples: [5, points] and [5, replicates, points] in task percentages."""
    assert all(x[m].shape==(5,e-FIRST+1) and samples[m].shape==(5,5000,e-FIRST+1) for m,e in end.items())
    a=views(x,end)
    b=views(samples,end)
    assert list(a)==list(b)
    base=np.array([v.mean() for v in a.values()])
    reps=np.stack([v.mean(0) for v in b.values()],axis=-1)
    se=reps.std(0,ddof=1)
    assert np.isfinite(se).all() and min(se)>0
    crit=float(np.percentile((np.abs(reps-base)/se).max(1),95))
    low,high=np.percentile(reps,[2.5,97.5],axis=0)
    rows=[]
    for i,(m,e,k) in enumerate(a):
        y=base[i]
        width=crit*se[i]
        rows.append(dict(method=m,end=e,kind=k,value=y,task=(a[m,e,k]/5).tolist(),
                         single=[low[i],high[i]],joint=[y-width,y+width]))
    return dict(n=len(rows),critical=crit,results=rows)
