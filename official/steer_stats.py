"""Slot-paired differences for policies running the same frozen actor at its native scale."""
import numpy as np
from probe_stats import intervals
from steer_policy import AMPS
from steer_source import ORIGINAL

SEED=90123
ORDER=(ORIGINAL,'vplus72','vhalf72','vback72')
NAMES=('plus_base','half_base','back_base','plus_half','plus_back')
PAIRS=((1,0),(2,0),(3,0),(1,2),(1,3))
assert set(ORDER[1:])==set(AMPS)


def differences(x):
    assert x.shape[-1]==4 and np.isfinite(x).all()
    result={k:x[...,a]-x[...,b] for k,(a,b) in zip(NAMES,PAIRS,strict=True)}
    for k,v in [('plus_half','half_base'),('plus_back','back_base')]:
        np.testing.assert_allclose(result[k]+result[v],result['plus_base'],atol=1.e-12,rtol=0.)
    return result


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
    for key,(a,b) in zip(NAMES,PAIRS,strict=True):
        # Rows are reference outcomes. Columns are new outcomes.
        from_to=np.stack([np.bincount((u*3+v).ravel().astype(int),minlength=9).reshape(3,3)
                          for u,v in zip(z[...,b].transpose(1,0,2),z[...,a].transpose(1,0,2),strict=True)])
        assert (from_to.sum((1,2))==slots.size//5).all()
        change=y[...,a].astype(np.int8)-y[...,b].astype(np.int8)
        np.testing.assert_array_equal(change.sum((0,2)),from_to[:,:,0].sum(1)-from_to[:,0].sum(1))
        net=int(change.sum())
        item=d['items'][key]
        assert abs(item['pp']-net*100./slots.size)<1.e-10
        item.update(left=ORDER[a],right=ORDER[b],net=net,
                    gained=int((change>0).sum()),lost=int((change<0).sum()),
                    by_task=change.sum((0,2)).tolist(),by_bank=change.sum((1,2)).tolist(),
                    safety=int((z[...,a]==1).sum()-(z[...,b]==1).sum()),
                    timeout=int((z[...,a]==2).sum()-(z[...,b]==2).sum()),
                    reference_to_variant=from_to.tolist())
        assert item['net']==item['gained']-item['lost']==-item['safety']-item['timeout']
    return dict(**d,order=ORDER,primary=NAMES[0],passed=d['items'][NAMES[0]]['direction']=='positive',
                draws=reps,seed=SEED,strata=25)
