"""Independent checks for the 55 simultaneous comparisons and distance-to-best bounds."""
import json
import numpy as np

from eleven_stats import METHODS,PAIRS,SEED,analyze,differences,inputs


def independent(y,slot,n):
    """Slow reference. Expand sampled slots back to their full list of trials."""
    gen = np.random.default_rng(SEED)
    out = np.zeros((n,11))
    for b in range(5):
        for t in range(5):
            key = slot[b,t]
            ids = np.unique(key)
            for j in range(n):
                pick = gen.integers(len(ids),size=len(ids))
                rows = np.concatenate([np.flatnonzero(key==ids[k]) for k in pick])
                out[j] += (y[b,t,rows]==0).mean(axis=(0,1))*4
    return out


def test():
    assert inputs(88)[0][0]=='clock' and inputs(89)[0][0]=='seven'
    assert len(PAIRS)==len(set(PAIRS))==55
    key = np.tile([19,4,6,6,6,78,78,11,3,3,3,3,3,1,1,1],(5,5,1))
    rng = np.random.default_rng(9643)
    shape = (*key.shape,8,11)
    y = (rng.random(shape)<np.linspace(.8,.15,11)) * rng.integers(1,3,size=shape)
    data = analyze(y,key,200)
    json.dumps(data,allow_nan=False)
    assert data['slots']==175 and data['trials']==400
    avg = (y==0).mean(axis=(0,1,2,3))*100
    boot = independent(y,key,200)
    expected = np.stack([boot[:,i]-boot[:,j] for i in range(11) for j in range(i+1,11)],axis=1)
    delta = np.array([avg[i]-avg[j] for i in range(11) for j in range(i+1,11)])
    se = np.std(expected,axis=0,ddof=1)
    q = np.quantile(np.max(abs(expected-delta)/se,axis=1),.95)
    np.testing.assert_allclose(data['critical'],q,rtol=1e-11)
    for k,(a,b) in enumerate(PAIRS):
        row = data['items'][a+'_'+b]
        np.testing.assert_allclose([row['pp'],row['se']],[delta[k],se[k]],atol=1e-10)
        np.testing.assert_allclose(row['joint'],delta[k]+np.array([-1,1])*q*se[k],atol=1e-10)
    for i,m in enumerate(METHODS):
        u = data['gaps'][m]
        half = np.std(boot-boot[:,i,None],axis=0,ddof=1)*q
        np.testing.assert_allclose(u['distance'],avg.max()-avg[i],atol=1e-10)
        np.testing.assert_allclose(u['joint'],[(avg-avg[i]-half).max(),(avg-avg[i]+half).max()],atol=1e-10)
        assert set(u['excluded_by'])=={METHODS[j] for j in range(11) if avg[j]-avg[i]>half[j]}
    assert data['gaps']['A']['joint'][0]==0 and data['gaps']['P']['joint'][0]>0
    y[...,1]=y[...,0]
    missing=analyze(y,key,100)
    assert missing['items']['P_M']['joint'] is None and missing['gaps'] is None
    assert all(v==0 for v in differences(np.ones(11)).values())
    for bad in (y[:-1],y[:,:,:,:,:-1],np.full_like(y,3)):
        try:
            analyze(bad,key,100)
        except AssertionError:
            continue
        raise AssertionError('invalid input accepted')
    print('55 pairs, 11 gap intervals, identical groups, malformed inputs OK')


if __name__=='__main__':
    test()
