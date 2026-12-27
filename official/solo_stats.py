"""No-split attribution of the full 72k-anchored feedback over the first 4k segment."""
from itertools import product
import numpy as np
from aim_effects import draw_by_task,SEED
from probe_stats import intervals,RESULTS

AGES=(73,74,75,76)
ARMS=('plain','baseredo','aimzero','aimstep','solozero','solostep')
CODES=('P','E','I','J','I0','J0')
ORDER=tuple(product(ARMS,AGES))
EFFECTS=('J_J0','E_P','pull','advice','I_I0','J0_I0','J0_P','I0_P','J_I','J_P')
NAMES=tuple(f'{k}_{a}' for k in EFFECTS for a in (*AGES,'mean'))
assert len(set(NAMES))==len(NAMES)==50


def contrast(x):
    assert x.shape[-1]==len(ORDER) and np.isfinite(x).all()
    p,e,i,j,m,n=np.moveaxis(x.reshape(*x.shape[:-1],6,4),-2,0)
    raw=j-n,e-p,(i-e)-(m-p),(j-i)-(n-m),i-m,n-m,n-p,m-p,j-i,j-p
    np.testing.assert_allclose(sum(raw[1:4]),raw[0],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(raw[1]+raw[2],raw[4],atol=1.e-12,rtol=0)
    ans={}
    for name,v in zip(EFFECTS,raw,strict=True):
        for t,a in enumerate(AGES):
            ans[f'{name}_{a}']=v[...,t]
        ans[f'{name}_mean']=v.mean(-1)
    assert tuple(ans)==NAMES
    return ans


def analyze(y,slots,reps=5000):
    assert slots.shape==y.shape[:-1] and y.shape[-1]==24 and slots.shape[:2]==(5,5)
    assert np.isin(y,[0,1,2]).all() and y.dtype.kind in 'iu'
    counts=np.stack([(y==k).sum((0,2)) for k in range(3)])
    assert counts.shape==(3,5,24) and (counts.sum(0)==slots.size//5).all()
    value=contrast(counts[0].sum(0)*(100./slots.size))
    sample=contrast(draw_by_task(y==0,slots,reps).mean(0))
    d=intervals(value,sample,NAMES)
    def win(k):
        v=d['items'][k+'_mean']
        return v['direction']=='positive'
    # Rows are J0, columns are J. Keep the common no-split denominator explicit.
    m=y.reshape(*slots.shape,6,4)
    tab=np.stack([((m[...,5,:]==a)&(m[...,3,:]==b)).sum((0,2)) for a,b in product(range(3),repeat=2)])
    tab=tab.reshape(3,3,5,4).transpose(3,2,0,1)
    base=counts.reshape(3,5,6,4)
    for index,axis in ((3,2),(5,3)):
        np.testing.assert_array_equal(tab.sum(axis),base[:,:,index,:].transpose(2,1,0))
    return dict(**d,steps_per_arm=4096*2*32*4000,trials=int(slots.size),outcomes=RESULTS,methods=CODES,
                order=ORDER,counts=counts.tolist(),switches=tab.tolist(),seed=SEED,replicates=reps,
                added_split=win('J_J0'),solo_gain=win('J0_I0') and win('J0_P'))
