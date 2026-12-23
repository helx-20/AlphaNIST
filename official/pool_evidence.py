"""Read the training-only catalog and reconstruct a common, fixed CDF from the reset tape."""
import numpy as np
import torch
from pool_catalog import location,score_table,SIZE,WIDTH,COUNTS
from pool_publish import BANK,REFERENCE,TABLE,MATERIAL
from search_trial import SAFETY
from state_risk import load,digest
from target_training import fingerprint


def inputs(root):
    folder=location(root)
    assert digest(folder/'shared.pt')==BANK and digest(folder/'reference.pt')==REFERENCE
    b,r=[load(folder/f'{k}.pt') for k in ('shared','reference')]
    assert r['bank']==BANK and r['model']==SAFETY
    assert [m['material'] for m in b['materials']]==[MATERIAL]*2
    cells=b['cells']
    risk=r['scores']
    tasks=(cells%5).numpy()
    assert cells.shape==(SIZE,) and np.bincount(tasks).tolist()==COUNTS
    p,q=score_table(cells,risk)
    assert fingerprint([p,q])==TABLE
    return tasks,risk.numpy(),p.numpy(),q.numpy()


def starts(draws,seed,ticks,tasks,p,q):
    assert draws['seed']==760000+seed and draws['tick']==ticks
    assert tasks.shape==p.shape==q.shape==(SIZE,) and (q>=.5/SIZE).all()
    resets=draws['resets'].numpy()
    u=draws['uniforms'].numpy()
    n=draws['total']
    assert resets.shape==(n,2) and u.shape==(n,) and resets.dtype.kind in 'iu'
    assert u.dtype==np.float64 and (u>=0).all() and (u<1).all()
    at,slot=resets.astype(np.int64).T
    assert np.array_equal(np.sort(at[:WIDTH]),np.arange(WIDTH))
    assert len(np.unique(at))==n and at.max()<(ticks+1)*WIDTH
    assert (np.diff(at//WIDTH)>=0).all()
    cdf=q.cumsum()
    assert abs(cdf[-1]-1)<1.e-10
    cdf[-1]=1.
    assert np.array_equal(slot,np.searchsorted(cdf,u,side='right'))
    hist=np.bincount(slot,minlength=SIZE)
    for k,h in [('p',p),('q',q),('draws',hist),('unique',hist>0),('weighted_draws',hist*p/q)]:
        np.testing.assert_allclose(draws[k],np.bincount(tasks,weights=h,minlength=5),atol=1.e-10,rtol=1.e-10)
    w=p[slot]/q[slot]
    np.testing.assert_allclose(draws['reset_ess'],w.sum()**2/(w@w),rtol=1.e-9,atol=1.e-8)
    return at,slot,u


def births(at,slot,origin,which):
    order=at.argsort()
    idx=order[np.searchsorted(at[order],origin)]
    assert np.array_equal(at[idx],origin) and np.array_equal(slot[idx],which)
