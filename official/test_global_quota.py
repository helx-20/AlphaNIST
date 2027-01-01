"""Independent small problems, all 20 offsets, sparse inputs, and rank-sized random arrays."""
import itertools
import math
import torch
import numpy as np
from global_quota import quota,layout,weights,metrics,budget,profiles,check_optimal,CYCLE

torch.set_num_threads(2)
rng=np.random.default_rng(168813)


def test_quota(d):
    options=np.array([(0,)+sep+(20,) for sep in itertools.combinations(range(1,20),d-1)])
    choices=np.diff(options,axis=1)
    for z in (rng.random(d),np.zeros(d),np.arange(d),np.ones(d),np.eye(1,d).ravel()):
        value=torch.tensor(z,dtype=torch.float64)
        c=quota(value,d)
        assert c.sum()==20 and c.min()>=1
        check_optimal(value,c)
        assert abs((z/c.numpy()).sum()-(z/choices).sum(1).min())<1.e-10
    return len(choices)


def test_order(d,values,full=False):
    x=torch.tensor(values,dtype=torch.float64)
    n=len(x)
    v=x.square().sum(1)
    c=quota(v,d)
    order=torch.from_numpy(rng.permutation(n))
    ranked=order[np.argsort(c[order].numpy(),kind='stable')]
    exact=np.repeat(ranked.numpy(),c[ranked].numpy()).reshape(-1,20)
    w=torch.tensor(rng.uniform(.01,2,n))
    weight,err=weights(w,c,d)
    g=x.reshape(-1,4,x.shape[1])
    m=metrics(g@g.mT,c,d)
    lo,hi=m[:2]
    raw=(x-x.mean(0)).square().sum()*(d-1)/(n*(n-1))
    assert lo-1.e-8<=raw<=hi+1.e-8 and m[5]<=1.e-20
    draws=[]
    for z in range(20):
        picks=layout(c,order,torch.tensor(z),d)
        assert picks.shape==(20,n//d)
        assert np.array_equal(picks.numpy(),exact[:,(z+np.array(CYCLE))%20].T)
        if z==0:
            for p in picks:assert p.unique().numel()==len(p)
            actual=(weight[picks,None]*x[picks]).mean((0,1))
            torch.testing.assert_close(actual,(w[:,None]*x).mean(0))
        if not full:draws.append((weight[picks,None]*x[picks]).mean(1))
    if not full:
        torch.testing.assert_close(torch.stack(draws).mean(0),(w[:,None]*x).mean(0).expand(20,-1))
    return m


def brute(c,d):
    # All independent permutations in the quota classes, independent of the random offset.
    n=len(c)
    assert sum(c)==n*20//d
    classes=[np.flatnonzero(np.array(c)==j) for j in sorted(set(c))]
    order=np.array([np.concatenate(o) for o in itertools.product(*(itertools.permutations(x) for x in classes))])
    x=rng.normal(size=(n,7))
    cs=np.asarray(c)
    r=np.repeat(order,cs[order[0]],axis=1).reshape(len(order),-1,20)
    coeff=20./(cs*d)
    B=profiles('cpu').numpy()
    out=[]
    for shift in range(20):
        batches=r[:,:,(np.asarray(CYCLE)+shift)%20]
        means=((x*coeff[:,None])[batches]).mean(1)
        err=B@(means-x.mean(0))
        out.append((err**2).sum(2).mean(0))
    compare=np.mean(out,axis=0)
    cap=budget(torch.tensor(c),torch.tensor((x**2).sum(1))).numpy()
    assert np.all(cap>=compare-1.e-10),(compare,cap)
    assert cap[3]<1.e-20


if __name__=='__main__':
    print('compositions',test_quota(4),test_quota(8))
    for c,d in [([1,4,5,10],4),([1,1,3,3,5,5,11,11],4),([2]*4+[3]*4,8),
                ([1,1,1,1,2,2,2,10],8),([20,1,1,1,1,2,4,10],4),
                ([5,5,5,5],4),([1,1,1,2,2,4,4,5],8)]:
        brute(c,d)
    for d in (4,8):
        for n in (8,16,64,512):
            for s in (0,.25,3):
                test_order(d,rng.normal(size=(n,5))*np.exp(s*rng.normal(size=(n,1))))
        test_order(d,np.zeros((32,5)))
        test_order(d,np.eye(64,5))
        print('card-sized',d,test_order(d,rng.normal(size=(131072,7)),True)[:7].tolist())
    print('OK')
