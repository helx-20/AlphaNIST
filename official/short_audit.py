"""Independent audit for the row-to-physical-index map, probabilities and selected losses."""
from hashlib import sha256
import numpy as np

UNIT = 8


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def verify(row,z,method,rank,u,n,unit=UNIT):
    assert method=='focus' and rank in (0,1) and n>0 and unit in (1,8) and 1<=u<=2000
    assert row['step']==u and row['unit']==unit
    assert z.shape==(128,n) and z.dtype==np.float32 and 0<z.min()<=z.max()<2.79
    # Each block lasts 32 ticks. Reshape physical [time, lane] before forming units.
    physical=np.arange(128*n,dtype=np.int64).reshape(4,32,n).transpose(0,2,1).copy()
    flat=physical.reshape(-1,unit)
    w=z.ravel()[flat].astype(np.float64)
    adv=row['advantage'].numpy()
    assert adv.shape==(4*n,32) and adv.dtype==np.float32 and np.isfinite(adv).all()
    assert digest(adv)==row['adv_hash']
    np.testing.assert_allclose([adv.mean(dtype=np.float64),adv.std(dtype=np.float64,ddof=1)+1.e-8],
                               [row['avg'],row['sd']],rtol=2.e-5,atol=1.e-7)
    centered=adv.astype(np.float64).ravel()
    centered-=centered.mean()
    score=np.sqrt((centered*centered).reshape(-1,unit).sum(1))*w.mean(1)
    score=np.where(score>0,score,1.e-15)
    lower=np.maximum(.125,w.max(1)/11.16)
    m=len(score)//4
    # Independently bracket the total; match the training selector's binary64 convention.
    a,b=0.,1./np.partition(score,3*m)[3*m]
    for _ in range(54):
        midpoint=.5*(a+b)
        size=np.minimum(1.,np.maximum(lower,score*midpoint)).sum()
        if size<m:
            a=midpoint
        else:
            b=midpoint
    pi=np.clip(score*(.5*(a+b)),lower,1.)
    assert digest(pi)==row['pi_hash'] and pi.min()==row['qmin'] and pi.max()==row['qmax']
    assert abs(pi.sum()-m)<1.e-8 and ((lower<=pi)&(pi<=1)).all()
    rng=np.random.default_rng([118840,u,rank])
    order=rng.permutation(4*m)
    r=float(rng.random())
    assert row['offset']==r
    edges=np.cumsum(pi[order],dtype=np.longdouble)
    assert abs(edges[-1]-m)<1.e-8
    edges[-1]=m
    # Count lattice points in left-closed, right-open intervals.
    hits=np.diff(np.ceil(np.r_[0.,edges]-r))
    assert np.isin(hits,[0.,1.]).all() and hits.sum()==m
    ids=order[hits==1]
    saved=row['ids'].numpy()
    assert saved.shape==(m,) and saved.dtype==np.int32 and np.array_equal(ids,saved)
    chosen=flat[ids].reshape(n,32).T
    assert digest(chosen+(u-1)*n*128)==row['index_hash']
    mask=np.ones((128,n),dtype=np.int8)
    mask.ravel()[chosen]=0
    assert np.count_nonzero(mask==0)==32*n
    by=row['groups'].numpy()
    assert by.shape==(2,2,5) and by.dtype==np.int64 and (by>=0).all()
    assert np.array_equal(by.sum((1,2)),[n*32,n*96])
    norm=(w*(.25/pi)[:,None]).astype(np.float32)
    corrected=np.empty_like(z)
    corrected.ravel()[flat]=norm
    picked=corrected.ravel()[chosen]
    assert digest(picked)==row['fixed'] and 0<corrected.min()<=corrected.max()<2.8
    check=picked.astype(np.float64)
    np.testing.assert_allclose([z.mean(dtype=np.float64),w[ids].sum(),check.sum(),(check**2).sum(),check.max()],
                               [row[k] for k in ('mass','original','weight','square','maximum')],rtol=1.e-11,atol=1.e-12)
    return mask,by,corrected
