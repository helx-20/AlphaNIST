"""Two independently stratified samples. Recompute references and costs on every draw."""
import numpy as np
from drift_order import NAMES
from refit_stats import PAIRS
from stream_evidence import METRICS
from stream_stats import normalize,product,tag

SEED=76311225
KEYS=tuple(tag(NAMES,*p) for p in PAIRS)+('drift_old32','drift_new8','drift_gap')


def identical(detail):
    overlap=np.asarray(detail['overlap'])
    n=np.asarray([detail['schedules'][k]['n'] for k in NAMES])
    np.testing.assert_array_equal(overlap.diagonal(),n)
    assert np.array_equal(overlap,overlap.T) and (overlap>=0).all() and (overlap<=n).all()
    return [key for key,(i,j) in zip(KEYS[:10],PAIRS,strict=True) if j>=0 and n[i]==overlap[i,j]==n[j]]


def contrasts(old,now):
    v0,d0=product(normalize(old),((0,-1),(3,-1),(3,0)))
    v1,d1=product(normalize(now),PAIRS)
    assert np.isfinite(v0).all() and np.isfinite(v1).all()
    assert (v0>0.).all() and (v1>0.).all()
    a=d0/v0[...,None]
    b=d1/v1[...,None]
    c=b[...,[0,1,4]]-a
    np.testing.assert_allclose(c[...,2],c[...,1]-c[...,0],rtol=1.e-11,atol=1.e-14)
    return np.concatenate((b,c),-1)


def sums(a,rng,reps):
    assert a.shape==(3,96,17) and np.isfinite(a).all()
    assert (a[:,:,[0,4]]>0).all() and (a[:,:,1]>0).all()
    out=[a.sum((0,1))[None]]
    for start in range(0,reps,250):
        w=rng.multinomial(96,np.full(96,1/96.),size=(min(250,reps-start),3))
        out.append(np.einsum('bki,kij->bj',w.astype(float),a,optimize=True))
    return np.concatenate(out)


def direction(lo,hi):
    return -1 if hi<0 else 1 if lo>0 else 0


def compare(old,now,same=(),reps=10000):
    assert set(same)<=set(KEYS[4:10]) and reps>=2
    rng=np.random.default_rng(SEED)
    left=sums(old,rng,reps)
    right=sums(now,rng,reps)
    invalid=int(((left[:,1:4]<=0)|(right[:,1:4]<=0)).any(1).sum())
    out=dict(reps=reps,seed=SEED,family=26,identical=list(same),invalid=invalid,
             used=26-2*len(same),mean72=normalize(left[0]).tolist(),mean80=normalize(right[0]).tolist(),
             critical=None,degenerate=[],scales={},verdict={})
    if invalid:
        return out
    d=contrasts(left,right)
    assert d.shape==(reps+1,2,13) and np.isfinite(d).all()
    good=np.array([key not in same for key in KEYS])
    assert np.max(np.abs(d[:,:,~good]),initial=0.)<1.e-13
    se=d[1:].std(0,ddof=1)
    deg=(se<=1.e-14)&good[None,:]
    if not deg.any():
        peak=(np.abs(d[1:,:,good]-d[0][:,good])/se[:,good]).max(axis=(1,2))
        out['critical']=float(np.quantile(peak,.95))
    for k,m in enumerate(METRICS):
        rows=out['scales'][m]={}
        for i,key in enumerate(KEYS):
            if deg[k,i]:
                out['degenerate'].append([m,key])
            x=float(d[0,k,i])
            s=float(se[k,i])
            row=rows[key]=dict(value=x,se=s,joint=None,direction=None)
            if good[i] and out['critical'] is not None:
                w=out['critical']*s
                row.update(joint=[x-w,x+w],direction=direction(x-w,x+w))
    for i,name in enumerate(KEYS):
        a,b=[out['scales'][m][name]['direction'] for m in METRICS]
        out['verdict'][name]=(None if a is None else a if a and a*b>=0 else 0)
    return out
