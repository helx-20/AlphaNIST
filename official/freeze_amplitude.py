"""Post hoc scale audit of actor gradients. Keep all cross-products off the original diagonal."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from freeze_report import read,sha,unregularized,ARMS
from freeze_stats import REPS,SEED

EXPECTED='7f5d5444bb202fec23b4f4f01f785e4b15e679ec86f99e99513966d8d2244ece'


def kernels(gram,m):
    """E <X_i, Y_j> and, when Y=X, 1/2 E ||X_i-X_j||², with i != j."""
    n=len(gram)
    assert gram.shape==(n,n) and m.shape[1]==n
    size=m.sum(1)
    count=size**2-(m*m).sum(1)
    if min(count)<=0:
        raise ValueError('a resample contains a single original batch')
    off=gram.copy()
    np.fill_diagonal(off,0.)
    cross=((m@off)*m).sum(1)/count
    v=((m*(size[:,None]-m))@np.diag(gram))/count-cross
    return cross,v


def delta(a,b,ab,m):
    """Row 0 is the measured sample. Following rows are paired bootstrap resamples."""
    ref,vr=kernels(a,m)
    signal,vg=kernels(b,m)
    projection,_=kernels(ab,m)
    assert min(vr)>0 and min(vg)>0
    d=vg*ref**2-vr*projection**2
    return dict(B=ref,C=projection,S=signal,V0=vr,V=vg,D=d,change=projection-ref)


def point(q):
    B,C,S,V,V0=[q[k][0] for k in ('B','C','S','V','V0')]
    if min(B,C)<=0:
        return None
    scale=C/B
    orthogonal=S-C*C/B
    out=dict(scale=scale,variance_pct=100*(V/(V0*scale**2)-1),
             orthogonal=orthogonal,orthogonal_scaled=orthogonal/scale**2,
             adjusted_error_pct=100*((V+orthogonal)/(V0*scale**2)-1))
    assert np.isclose(out['variance_pct']*C**2*V0/100,q['D'][0],atol=1.e-12,rtol=1.e-9)
    return out


def summary(result):
    """Each column has its own family of simultaneous intervals across the six estimators."""
    rows={k:{} for k in result}
    for label in next(iter(result.values())):
        error=np.stack([q[label][1:]-q[label][0] for q in result.values()])
        radius=np.percentile(abs(error).max(0),95)
        for k,q in result.items():
            x=q[label][0]
            rows[k][label]=dict(value=x,interval=np.percentile(q[label][1:],[2.5,97.5]).tolist(),
                                simultaneous=[x-radius,x+radius])
    for k,r in rows.items():
        q=result[k]
        clear=r['B']['simultaneous'][0]>0 and r['C']['simultaneous'][0]>0
        r['scale_adjusted']=point(q) if clear else None
    return rows


def resample(n):
    draws=np.random.default_rng(SEED).multinomial(n,[1/n]*n,size=REPS)
    return np.vstack([np.ones(n),draws])


def run(jobs,report):
    torch.set_num_threads(2)
    assert sha(report)==EXPECTED
    data=json.loads(report.read_bytes())
    n=data['comparison']['n']
    assert n==64
    seen={}
    def verified(arm):
        vec,info=read(jobs,arm,seen,False)
        assert info==data['records'][arm]
        return vec
    ent=unregularized(jobs)
    x=verified('control')['native']-ent
    a=x@x.T
    m=resample(n)
    rows={}
    for arm in ARMS[1:]:
        g=verified(arm)
        for col,y in g.items():
            y-=ent
            k=arm+'_'+col
            q=delta(a,y@y.T,x@y.T,m)
            src=data['comparison']['rows'][k]
            check=[q['V0'][0],q['V'][0],q['S'][0]-2*q['C'][0]+q['B'][0],q['B'][0]]
            explicit=[src['control'],src['candidate'],src['shift'],data['without_entropy']['norm2']]
            np.testing.assert_allclose(check,explicit,atol=1.e-12,rtol=1.e-9)
            rows[k]=q
        del g,y
    return dict(formal=EXPECTED,entropy_removed=True,seed=SEED,n=n,reps=REPS,
                distinct_original=True,rows=summary(rows))


if __name__=='__main__':
    out=run(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(out,allow_nan=False,indent=2))
