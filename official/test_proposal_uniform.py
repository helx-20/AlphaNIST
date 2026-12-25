"""Two-slot and finite-population checks for the reverse law, influence and bootstrap units."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from proposal_uniform_stats import (reverse,concentration,estimate,old_row,analyze,TAGS,NAMES)


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise RuntimeError('invalid input passed')


def run():
    q=np.array([.25,.75])
    p=np.array([.6,.4])
    i=np.array([0,1,1,1])
    v=np.array([[5.,-1.],[7.,9.]])
    t=np.array([10.,20.])
    x=v[i]*(p[i]/q[i])[:,None]**2
    a,r=reverse(q,i,t[i],x)
    z=concentration(a,r)
    assert z['inverse_max']==2. and z['r_max']==1.5 and np.isclose(z['mass'],1.,rtol=0.,atol=1.e-14)
    assert z['contributions'][2]['negative']==1 and z['contributions'][2]['max_share']>0
    np.testing.assert_allclose(a.mean(0),np.r_[15.,(v*(2*p)[:,None]**2).mean(0)])
    np.testing.assert_allclose(x.mean(0),(v*(p**2/q)[:,None]).sum(0))
    np.testing.assert_allclose(z['ess'],3.)
    u,_=reverse(np.array([.5,.5]),i,t[i],x)
    np.testing.assert_array_equal(u,np.column_stack([t[i],x]))
    for bad in [np.array([.24,.76]),np.array([.5,.51]),np.array([np.nan,.5])]:
        reject(lambda:reverse(bad,i,t[i],x))
    reject(lambda:reverse(q,i-1,t[i],x))
    reject(lambda:reverse(q,i,t[i]*0.,x))
    reject(lambda:reverse(q,i,t[i],x*np.nan))
    d=np.array([[1,5,3,6,2,5,10],[10,50,30,60,40,50,100]],float)
    y,ok=estimate(d)
    assert ok.all()
    np.testing.assert_allclose(y,[[.5,.5],[-.25,-.25]])
    d[1,4]=0.
    assert estimate(d)[1].tolist()==[True,False]
    rng=np.random.default_rng(123)
    t={k:np.column_stack((rng.integers(3,30,288),rng.uniform(3,9,(288,6)))) for k in TAGS}
    result=analyze(t,200,892)
    assert result['valid'] and result['family']==6
    rng=np.random.default_rng(892)
    for key in TAGS:
        runs=sum(rng.multinomial(96,[1/96]*96,size=200)@part for part in np.split(t[key],3))
        for j,k in enumerate(('raw','adam')):
            sample=runs[:,1]*runs[:,2+j]/(runs[:,4]*runs[:,5+j])-1.
            np.testing.assert_allclose(result['rows'][key][k]['se'],sample.std(ddof=1))
    t['review'][:,1:]=2.
    assert not analyze(t,30)['valid']
    t['review'][:,4]=-1.
    assert not analyze(t,30)['valid']
    print('reverse law, signed moments, influence and joint resampling OK')


def fixture(f,sig):
    raw=Path(f).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sig
    d=json.loads(raw)
    assert tuple(d['names'])==NAMES
    for tag in TAGS[:2]:
        z=d['data'][tag]
        t=old_row(z)
        print(tag,estimate(t.sum(0,keepdims=True))[0].tolist())
        z['totals'][0][10]+=1.
        reject(lambda:old_row(z))


if __name__=='__main__':
    run()
    if len(sys.argv)>1:
        fixture(*sys.argv[1:])
