"""Bounds, ties, mass, and per-task scale invariance of the reset rule."""
import numpy as np
import torch

from bounded_reset import allocate,from_knots,LIMITS
from target_reset import probabilities


def test():
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(30019)
    for n in [5,13,27,8192]:
        task=torch.arange(n)%5
        task=task[torch.randperm(n,generator=rng)]
        p,_=probabilities(task)
        for m,cap in LIMITS.items():
            for s in [p.clone(),torch.exp(2*torch.randn(n,generator=rng,dtype=torch.float64)),
                      torch.where(torch.arange(n)%7==0,1.e4*p,p)]:
                q=allocate(task,s,m)
                q2=allocate(task,s*(task.double()+1),m)
                torch.testing.assert_close(q,q2,rtol=1.e-12,atol=1.e-15)
                assert (p/q<=2).all() and (cap is None or (p/q>=.25).all())
                for j in range(5):
                    take=task==j
                    assert abs(q[take].sum().item()-.2)<1.e-13
                    target=from_knots(s[take].numpy(),cap)
                    np.testing.assert_allclose(q[take].numpy(),target,rtol=1.e-12,atol=1.e-15)
                    if torch.unique(s[take]).numel()==1:
                        torch.testing.assert_close(q[take],p[take],rtol=1.e-12,atol=1.e-15)
    task=torch.arange(50)%5
    scores=torch.ones(50,dtype=torch.float64)
    scores[:5]=1.e4
    p,_=probabilities(task)
    for m,expected in [('bandfloor',[5.5]+[.5]*9),('bandlimit',[4.]+[2/3]*9)]:
        q=allocate(task,scores,m)
        for j in range(5):
            np.testing.assert_allclose((q/p)[j::5].numpy(),expected,atol=1.e-13)
    for val in (0.,-1.,float('nan'),float('inf')):
        scores[0]=val
        try:
            allocate(task,scores,'bandfloor')
        except AssertionError:
            continue
        raise AssertionError('accepted invalid score')
    print('BOUNDED_RESET_OK')


if __name__=='__main__':
    test()
