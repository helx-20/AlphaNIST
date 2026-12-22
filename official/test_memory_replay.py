"""Compare proposals with the training code and exactly enumerate tiny laws."""
import numpy as np
import torch

from memory_replay import aggregate, estimates, group, laws, metrics, proposal
from online_starts import propose


def test():
    rng=np.random.default_rng(196)
    cells=np.tile(np.arange(35),47)
    rng.shuffle(cells)
    h=rng.integers(0,300,len(cells))
    n=np.column_stack((h*rng.integers(1,351,len(h)),h,rng.binomial(h,.024))).astype(float)
    q,r=laws(cells,n,n*2,n*3)
    assert r==.5
    for ref,k,f in [('history','history',1),('long','long',2),('cell900','cellvar',2),
                    ('cell300','cellvar',1),('type900','cell',2)]:
        v=propose(torch.tensor(cells),torch.tensor(n*f),k)
        np.testing.assert_allclose(q[ref],v.numpy(),rtol=1e-12,atol=1e-15)
    for a,b in [('equal_total','history'),('boost','long')]:
        np.testing.assert_array_equal(q[a],q[b])
    new=proposal(cells,np.zeros_like(n))
    np.testing.assert_allclose(new,q['ordinary'],atol=1e-15,rtol=0)
    for x in q.values():
        np.testing.assert_allclose(np.bincount(cells%5,x),.2)
        assert (q['ordinary']/x<=2).all()
    # 25 starts at slot A and 75 at B. A costs 2 actions with 60% failure,
    # B costs 10 actions with 4% failure. Switch to 3:1 and hold 800 steps.
    p=np.array([.5,.5])
    logged=np.array([.25,.75])
    alt=logged[::-1]
    obs=np.array([[50,25,15],[750,75,3]])
    projected=metrics(p,logged,alt,obs)
    weight=np.array([2/3.,2.])
    failed=np.array([90,2])
    expected=[200,92,weight@failed,weight**2@failed]
    np.testing.assert_allclose(projected,expected)
    np.testing.assert_allclose(metrics(p,logged,logged,obs),
                               [100,18,15*2+3*2/3,15*4+3*4/9])
    neutral=estimates(metrics(p,logged,p,obs))
    assert abs(neutral['ess']-neutral['failures'])<1e-10
    row=estimates(projected)
    row.update(tv300=.5,tv900=0,near_assembly=.2,near_grasp=.25)
    for key in ['tv300','tv900','near_assembly','near_grasp']:
        neutral[key]=0.
    out=aggregate([dict(steps=800,windows=1,laws=dict(ordinary=neutral,alt=row))]*3)
    assert abs(out['laws']['alt']['ess']-3*row['ess'])<1e-8
    assert abs(out['laws']['alt']['tv300']-.5)<1e-12
    assert estimates([3,0,0,0])['ess']==0
    np.testing.assert_array_equal(group(np.array([1,1,2]),np.array([1,2,3]),np.array([1,3,2]),3),
                                  [[0,0,0],[3,2,1],[3,1,1]])
    print('MEMORY_REPLAY_OK')


if __name__=='__main__':
    test()
