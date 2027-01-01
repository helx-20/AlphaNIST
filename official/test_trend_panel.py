"""Exhaustive endpoint contrasts and independent direct re-sampling with repeated slots."""
from itertools import product
import numpy as np
from trend_panel import M,CONTRAST,estimate,SEED


def direct(x):
    a,b,c,d=x
    slope=np.polyfit(np.arange(4),x,1)[0]
    return np.array([slope,b-a,c-a,d-a,(c+d-a-b)/2])


def test():
    for v in product(range(2),repeat=4):
        a=np.array(v)
        np.testing.assert_allclose(direct(a),M@(a[1:]-a[0]),atol=1e-12)
    y=np.random.default_rng(918).integers(0,2,(5,5,6,4)).astype(bool)
    slots=np.broadcast_to([0,0,1,2,2,2],y.shape[:3])
    result=estimate(y,slots,100)
    a=direct(y.mean((0,1,2))*100)
    boot=np.zeros((100,4))
    rng=np.random.default_rng(SEED)
    for i,j in product(range(5),repeat=2):
        for k,row in enumerate(rng.integers(0,3,size=(100,3))):
            ix=np.concatenate([np.flatnonzero(slots[i,j]==s) for s in row])
            boot[k]+=4*y[i,j,ix].mean(0)
    x=np.stack([direct(r) for r in boot])
    se=x.std(0,ddof=1)
    t=np.quantile(np.abs((x-a)/se).max(1),.95)
    for i,name in enumerate(CONTRAST):
        item=result['items'][name]
        np.testing.assert_allclose([item['pp'],item['se']],[a[i],se[i]],atol=1e-11)
        np.testing.assert_allclose(item['joint'],[a[i]-t*se[i],a[i]+t*se[i]],atol=1e-11)
    print('OK all 16 trend patterns and 100 shared clustered draws')


if __name__=='__main__':
    test()
