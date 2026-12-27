"""One simultaneous family for the four intervention arms across eight checkpoints."""
from itertools import product
import numpy as np
from probe_stats import intervals, AGES, RESULTS
from sprint_stats import design,labels

METHODS=('plain','focusbase','focusmean','aimzero','aimstep','rayzero','raystep')
ORDER=tuple(product(METHODS,AGES))
EFFECTS=('J_I','L_K','J_P','L_P','I_E','K_E','J_E','L_E','J_G','L_G','J_L','interaction')
NAMES=tuple(f'{m}_{k}' for m,k in product(EFFECTS,labels(8)))
assert len(NAMES)==len(set(NAMES))==132
SEED=93123


def draw_by_task(matrix,slots,reps):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def contrast(y):
    assert y.shape[-1]==len(ORDER) and np.isfinite(y).all()
    p,e,g,i,j,k,l=np.moveaxis(y.reshape(*y.shape[:-1],7,8),-2,0)
    terms=(j-i,l-k,j-p,l-p,i-e,k-e,j-e,l-e,j-g,l-g,j-l,(j-i)-(l-k))
    out={}
    for m,t in zip(EFFECTS,terms,strict=True):
        z=t@design(8).T
        for idx,name in enumerate(labels(8)):
            out[f'{m}_{name}']=z[...,idx]
    assert tuple(out)==NAMES
    np.testing.assert_allclose(terms[11],(j-l)-(i-k),rtol=0.,atol=1.e-10)
    return out


def decide(d):
    assert set(d)==set(NAMES)
    out={}
    for m in EFFECTS:
        cuts=[d[f'{m}_{k}']['joint'] for k in ('mean','slope','shift')]
        signs=[z[0]>0 if z else None for z in cuts]
        out[m]=dict(average=signs[0],slope=signs[1],shift=signs[2],
                    accelerating=None if None in signs else all(signs))
    return out


def analyze(raw,slots,control,reps=5000):
    assert set(raw)==set(ORDER) and slots.shape[:2]==(5,5) and slots.dtype.kind in 'iu'
    data=[np.stack([raw[k][out] for k in ORDER],axis=-1) for out in RESULTS]
    assert all(z.dtype==np.bool_ and z.shape==slots.shape+(56,) for z in data)
    assert (np.add.reduce(data,dtype=np.int8)==1).all()
    counts=np.stack([z.sum((0,2)) for z in data])
    assert counts.shape==(3,5,56) and (counts.sum(0)==5*slots.shape[2]).all()
    total=counts[0].sum(0)*(100./slots.size)
    x=contrast(total)
    y=contrast(draw_by_task(data[0],slots,reps).mean(0))
    if control is not None:
        for k in labels(8):
            for a,b,c in [('J_P','J_E','E_P'),('L_P','L_G','G_P'),('J_E','J_G','G_E')]:
                check=x[f'{a}_{k}']-x[f'{b}_{k}']
                np.testing.assert_allclose(check,control['items'][f'{c}_{k}']['pp'],rtol=0,atol=1.e-10)
    result=intervals(x,y,NAMES)
    signs=decide(result['items'])
    gains={}
    for m,b in (('J','I'),('L','K')):
        keep=[signs[m+'_'+k]['average'] for k in (b,'E','P')]
        gains[m]=None if None in keep else all(keep)
    return dict(**result,decisions=signs,gains=gains,seed=SEED,draws=reps,strata=25,
                order=ORDER,counts=counts.tolist(),outcomes=RESULTS)
