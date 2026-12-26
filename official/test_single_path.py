"""Check lane isolation, the linear effect, the null and bootstrap shapes."""
import numpy as np
from single_fit import (state,beta,gain,choose,scores,projected,grouping,difference,
                        rates,comparisons)
from single_check import audit,analyze
from single_post import run


def trial(rng,n=96):
    f=np.zeros((n,150))
    f[:,6:35:7]=1.
    f[:n//2,:35:7]=.0015
    w=np.resize(np.array([0,1,4,8]),n)
    eps=rng.normal(size=(n,3,8))
    eps[w==0,1]=eps[w==0,0]
    eps[w!=0,2]=eps[w!=0,1]
    success=(eps[:,:,0]>0).astype(float)
    return dict(width=w,policy=f,age=rng.integers(8,129,n),task=rng.integers(0,5,n),
                prob=rng.uniform(.25,.75,n),mu=rng.normal(size=(n,8)),value=rng.normal(size=n),
                eps=eps,success=success)


def test():
    rng=np.random.default_rng(546)
    a,b=[trial(rng,1024) for _ in range(2)]
    model,selection=choose(a,b)
    # Deliberately invalidate all the held-out branches in the fit records.
    for r in a,b:
        r['success'][:,1:]=np.nan
        r['eps'][:,1:]=np.nan
    again,check=choose(a,b)
    assert selection==check
    np.testing.assert_array_equal(beta(b,model),beta(b,again))
    x=trial(rng,24000)
    assert (gain(x,model)>.10 and rates(projected(x,model))>.1)
    assert abs(beta(x,model).mean(0)[0]-1./np.sqrt(2.*np.pi))<.04
    s=scores(x,model)
    g=grouping(x,s[:,0]>.22)
    assert np.all(g[:,0,1]==0)
    assert np.all(g[:,1:,3]==0)
    # Identical outcomes at all widths imply no diversity.
    x['success'][:]=1
    assert not difference(grouping(x,s[:,0]>.22)).any()
    report=analyze(*audit([trial(rng) for _ in range(384)]))
    assert report['head']['requested']==12 and report['geometry']['n']==16
    p=np.zeros(2)
    z=np.zeros((10000,2))
    z[5,1]=np.nan
    cmp=comparisons(['constant','missing'],p,z)
    assert cmp['comparisons']['constant']['interval'] is None
    assert cmp['comparisons']['missing'] is None
    records=[]
    for i in range(96):
        r=trial(rng)
        r['width'][:]=8
        r.update(boundary=rng.random((96,3)),left=np.full(96,8),steps=rng.integers(1,25,(96,3)))
        records.append(r)
    v=run(records)
    for r in records:
        r['success'][:,1]=1-r['success'][:,1]
        r['boundary'][:,1:]=np.nan
    q=run(records)
    assert v['cut']==q['cut']
    np.testing.assert_array_equal(np.array(q['samples'])[...,0],np.array(v['samples'])[...,0])
    for k in v['comparisons']:
        np.testing.assert_allclose(v['comparisons'][k]['point'],-q['comparisons'][k]['point'])
    print('SINGLE_PATH original-only ridge, analytic signal, no-outcome null, undefined and held-out checks')


if __name__=='__main__':
    test()
