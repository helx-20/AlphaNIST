"""Separate aggregate arithmetic, slope and pairing tests for native and scaled trajectories."""
import numpy as np
from road_stats import NATIVE,SCALE,CODES,PAIRS,contrast,analyze


def check(scaled):
    ages=SCALE if scaled else NATIVE
    col=1 if scaled else 4
    # Large deliberately discordant baseline must not influence a new-only slope.
    x=np.random.default_rng(149).normal(size=(13,len(ages),3))
    x[:,0,2]+=400
    results=contrast(x,scaled)
    assert len(results)==18
    for row,q in enumerate(x):
        def test(key,u):
            np.testing.assert_allclose(results[key][row],u,atol=1.e-12)
        def ranges(s):
            return s[:col].mean(),s[-2*col:-col].mean(),s[-col:].mean()
        for i,m in enumerate(CODES):
            v=q[:,i]
            a,b,c=ranges(v)
            test(m+'_gain',c-a)
            test(m+'_recent',c-b)
            start=0 if scaled else 4
            test(m+'_slope',np.polyfit(ages[start:],v[start:],1)[0])
        for l,r in PAIRS:
            d=q[:,CODES.index(l)]-q[:,CODES.index(r)]
            a,b,c=ranges(d)
            k=l+'_'+r
            test(k+'_all',d[col:].mean())
            test(k+'_late',c)
            test(k+'_change',c-a)
    rng=np.random.default_rng(88)
    y=rng.integers(0,3,(5,5,61,len(ages),3))
    slots=rng.integers(0,31,y.shape[:3])
    out=analyze(y,slots,scaled,100)
    assert out['family']==18 and out['seed']==(1171166 if scaled else 117116)
    assert out['trials']==25*61 and out['slots']==sum(len(set(x)) for bank in slots for x in bank)
    rates=contrast((y==0).mean((0,1,2))*100,scaled)
    for key,r in out['items'].items():
        np.testing.assert_allclose(r['pp'],rates[key],atol=1.e-12)
        assert r['se']>0 and r['joint'][0]<r['pp']<r['joint'][1]
    for j in range(5):
        t=y[...,j*col:(j+1)*col,:]
        table=np.stack([(t==i).sum((0,2,3))/col for i in range(3)])
        np.testing.assert_array_equal(table,np.asarray(out['window'])[:,:,j])
    try:
        analyze(np.repeat(y[...,:1],3,axis=-1),slots,scaled,100)
    except AssertionError:
        return
    raise AssertionError('identical methods should be flagged')


if __name__=='__main__':
    for s in (False,True):
        check(s)
    print('468 contrasts, 10 windows, 36 intervals and both degeneracies verified')
