"""Independently resample raw matched lanes, including non-uniform repeats per slot."""
import numpy as np
from itertools import product
from sustain_stats import SEED, CODES, KEYS, order, analyze, verdict, draw_by_task, contrast


def direct(y,slots):
    rng=np.random.default_rng(SEED)
    out=np.zeros((5,100,y.shape[-1]))
    for bank,labels in zip(y,slots,strict=True):
        for i,(v,keys) in enumerate(zip(bank,labels,strict=True)):
            names=np.unique(keys)
            for j,draw in enumerate(rng.choice(names,size=(100,len(names)))):
                rows=np.concatenate([v[keys==item] for item in draw])
                out[i,j]+=rows.mean(0)*20
    return out


def explicit(raw):
    # Directly form each time series before averaging and contrasting windows.
    p,b,r,u,v=np.moveaxis(raw[...,1:].reshape(*raw.shape[:-1],8,5),-1,0)
    out={}
    for k,z in zip(KEYS,(u-r,v-r,v-u,u-p,v-p),strict=True):
        out[k+'_first']=z[...,:4].mean(-1)
        out[k+'_second']=z[...,4:].mean(-1)
        out[k+'_full']=z.mean(-1)
        out[k+'_change']=(z[...,4:]-z[...,:4]).mean(-1)
    return out


def test():
    rng=np.random.default_rng(108)
    keys=np.broadcast_to(np.array([1,0,2,2,2,5,0]),(5,5,7))
    y=rng.integers(0,3,size=(*keys.shape,len(order())))
    z=direct(y==0,keys)
    np.testing.assert_allclose(draw_by_task(y==0,keys,100),z,atol=1.e-12)
    x=explicit((y==0).mean((0,1,2))*100)
    result=analyze(y,keys,100)
    assert result['seed']==SEED==1080824 and result['slots']==100 and result['family']==len(x)==20
    samples=explicit(z.mean(0))
    stats=[]
    for k,v in result['items'].items():
        np.testing.assert_allclose(v['pp'],x[k],atol=1.e-12)
        se=np.std(samples[k],ddof=1)
        np.testing.assert_allclose(v['se'],se,atol=1.e-12)
        stats.append(np.abs(samples[k]-x[k])/se)
    np.testing.assert_allclose(result['critical'],np.quantile(np.max(stats,axis=0),.95))
    null=analyze(np.zeros_like(y),keys,100)
    assert null['critical'] is None
    assert all(v['direction']=='undefined' for v in null['items'].values())
    for flags in product((False,True),repeat=6):
        data={}
        expected={}
        for m,(a,b,c) in zip(('T8','T24'),(flags[:3],flags[3:]),strict=True):
            for k,on in zip(('_MR_second','_P_second','_MR_change'),(a,b,c),strict=True):
                data[m+k]={'direction':'positive' if on else 'unresolved'}
            expected[m]=dict(improved=a and b,widening=c)
        assert verdict(data)==expected
    print('All 20 estimates, joint intervals, repeated slots and 64 decisions verified')


if __name__=='__main__':
    test()
