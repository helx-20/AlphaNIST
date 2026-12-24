"""Exploratory intervals for unstandardized first-action terms on the original paired batches."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from whole_stats import ARMS, SEED, REPS, draw, evaluate, gram, raw_trace

KEYS=('first','first_change','rest_covariance_change','raw_change','relative_first_change','at_zero_slope')


def decompose(g,w):
    n=w.shape[-1]
    assert g.shape==(2,3,n,3,n)
    def cv(i,j):
        a,b=evaluate(gram(g,i,j),w)
        np.testing.assert_allclose(b[0],a[0,0]*(n-1)/n,atol=1e-12)
        return a[:,0]
    v,f,h=cv(0,0),cv(1,1),cv(2,2)
    th,fh=cv(0,2),cv(1,2)
    assert (v>0).all() and (f>0).all() and (h>0).all()
    first=.25*h-fh
    cross=fh-th
    delta=.25*h-th
    np.testing.assert_allclose(first+cross,delta,atol=1e-12)
    # All ratios of covariances use equal within-stratum sample sizes.
    data=np.column_stack((f/v,first/v,cross/v,delta/v,first/f,-2*th/v))
    beta=max(0.,th[0]/h[0])
    change=(beta**2*h[0]-2*beta*th[0])/v[0]
    np.testing.assert_allclose(change,-max(0.,th[0])**2/(h[0]*v[0]),atol=1e-12)
    base=raw_trace(g)
    np.testing.assert_allclose(data[0,:4],[base[k] for k in KEYS[:4]],atol=1e-12)
    return data,dict(beta=float(beta),change=float(change))


def analyze(mats,reps=REPS):
    assert list(mats)==list(ARMS)
    w=draw(mats[ARMS[0]].shape[-1],reps,SEED)
    tables={}
    draws=[]
    for name,g in mats.items():
        a,fit=decompose(g,w)
        tables[name]=dict(in_sample=fit)
        draws.append(a)
    x=np.stack(draws,1)
    assert x.shape==(reps+1,len(ARMS),len(KEYS)) and np.isfinite(x).all()
    se=x[1:].std(axis=0,ddof=1)
    assert (se>0).all()
    mult=float(np.percentile((abs(x[1:]-x[0])/se).max(axis=(1,2)),95))
    for i,name in enumerate(ARMS):
        for j,key in enumerate(KEYS):
            p=x[0,i,j]
            d=mult*se[i,j]
            tables[name][key]=dict(value=float(p),joint=[float(p-d),float(p+d)])
    return dict(seed=SEED,reps=reps,critical=mult,family=int(se.size),arms=tables)


def run(jobs,source):
    from whole_audit import collect,form,sha
    assert sha(source)=='02c3ad81739abe81c9cb63a006e6653afb48a4800f72b53f1d8ee766bfb097ad'
    ref=json.loads(source.read_bytes())
    paired={}
    mats={}
    for m in ARMS:
        blocks=[]
        info=[]
        for part in ('first','second'):
            a,r=collect(jobs,m,part,paired)
            blocks.append(form(a[3:]))
            info+=r
            del a
        assert info==ref['files'][m]
        g=mats[m]=np.stack(blocks)
        np.testing.assert_allclose(raw_trace(g)['covariance'],ref['study']['arms'][m]['unstandardized']['covariance'],
                                   atol=1.e-12,rtol=1.e-10)
    return dict(source=sha(source),**analyze(mats))


if __name__=='__main__':
    torch.set_num_threads(6)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=1,allow_nan=False))
