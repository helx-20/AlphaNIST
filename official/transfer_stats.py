"""Three prespecified, jointly resampled transfer contrasts in percentage points."""
import numpy as np
from probe_stats import intervals
from steer_source import ORIGINAL as EARLY
from transfer_source import ORIGINAL

SEED=91123
ORDER=(EARLY,'vplus72',ORIGINAL,'vplus84')
NAMES=('transfer','gain_change','adjusted_change')
COEFFICIENTS=np.array([[0,0,-1,1],[1,-1,-1,1],[0,-1,0,1]],dtype=np.int64)


def differences(x):
    x=np.asarray(x)
    assert x.shape[-1]==4 and np.isfinite(x).all()
    z=x@COEFFICIENTS.T
    return {k:z[...,i] for i,k in enumerate(NAMES)}


def bootstrap(y,slots,reps):
    assert y.shape==(*slots.shape,4) and y.dtype==np.bool_
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and slots.shape[:2]==(5,5)
    assert reps%100==0 and reps>=100
    rng=np.random.default_rng(SEED)
    r=np.zeros((reps,4))
    for a in range(5):
        for b in range(5):
            unique,ix=np.unique(slots[a,b],return_inverse=True)
            n=np.bincount(ix)
            success=np.stack([np.bincount(ix,weights=q) for q in y[a,b].T],axis=1)
            assert success.shape==(len(n),4)
            for j in range(0,reps,100):
                p=rng.integers(len(n),size=(100,len(n)))
                h=np.stack([np.bincount(v,minlength=len(n)) for v in p]).astype(float)
                count=h@n
                np.testing.assert_array_equal(count,n[p].sum(1))
                r[j:j+100]+=(h@success)/count[:,None]
    return r*4.


def analyze(z,slots,reps=5000):
    assert z.shape==(*slots.shape,4) and z.dtype.kind in 'iu' and np.isin(z,[0,1,2]).all()
    y=z==0
    rates=y.mean((0,1,2))*100.
    d=intervals(differences(rates),differences(bootstrap(y,slots,reps)),NAMES)
    changes=[differences((z==k).astype(np.int8)) for k in range(3)]
    for key in NAMES:
        item=d['items'][key]
        v,u,t=(parts[key] for parts in changes)
        assert (v+u+t==0).all()
        net=int(v.sum())
        assert abs(net*100./slots.size-item['pp'])<1.e-10
        item.update(net=net,by_task=v.sum((0,2)).tolist(),by_bank=v.sum((1,2)).tolist(),
                    safety=int(u.sum()),timeout=int(t.sum()))
    matrices=[]
    for age,a,b in [(72000,0,1),(84000,2,3)]:
        m=np.stack([np.bincount((i*3+j).ravel().astype(int),minlength=9).reshape(3,3)
                    for i,j in zip(z[...,a].transpose(1,0,2),z[...,b].transpose(1,0,2),strict=True)])
        assert (m.sum((1,2))==slots.size//5).all()
        gained=m[:,1:,0].sum(1)
        lost=m[:,0,1:].sum(1)
        assert np.array_equal(gained-lost,y[...,b].sum((0,2))-y[...,a].sum((0,2)))
        matrices.append(dict(age=age,base_to_adjusted=m.tolist(),gained=int(gained.sum()),
                             lost=int(lost.sum()),net=int(gained.sum()-lost.sum())))
    assert matrices[1]['net']==d['items']['transfer']['net']
    assert matrices[1]['net']-matrices[0]['net']==d['items']['gain_change']['net']
    return dict(**d,order=ORDER,primary=NAMES[0],passed=d['items'][NAMES[0]]['direction']=='positive',
                draws=reps,seed=SEED,strata=25,transitions=matrices)
