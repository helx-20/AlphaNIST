"""Test a global law and an unequal-mass four-lane roulette without a simulator."""
import numpy as np
import torch
from pool_catalog import identities,score_table,SIZE,COUNTS
from light_split import Plan,transfer
from test_seed_selection import reject


def test_global():
    # A task with more slots gets more starts for equal risk. No per-task normalization.
    c=torch.arange(5).repeat_interleave(torch.tensor([2,3,5,7,13]))
    y=torch.ones_like(c,dtype=torch.float64)
    p,q=score_table(c,y)
    torch.testing.assert_close(q,torch.full_like(q,1/len(c)))
    assert p[0]!=p[-1] and q[0]==q[-1]
    y[:2]=0.
    y[-1]=.3
    p,q=score_table(c,y)
    expected=.5/len(c)+.5*y.numpy()/y.sum().item()
    np.testing.assert_allclose(q,expected,rtol=0,atol=1.e-15)
    np.testing.assert_allclose(np.bincount(c,weights=q*(p/q)),.2,rtol=0,atol=1.e-14)
    reject(lambda:score_table(c,y*0))
    reject(lambda:score_table(c,y*2))
    reject(lambda:score_table(c[:-13],y[:-13]))
    reject(lambda:score_table(c,y*float('nan')))
    c=torch.arange(5).repeat_interleave(torch.tensor(COUNTS))
    assert len(c)==SIZE
    y=torch.zeros(SIZE,dtype=torch.float64)
    y[-1]=1.
    p,q=score_table(c,y)
    assert q[-1]>.5 and (p/q).max()*4/3<2.8
    assert np.searchsorted(q.cumsum(0),.99999,side='right')==262143
    x=torch.zeros(4,72)
    x[1,0]=-0.
    assert len(identities(dict(cells=torch.tensor([0,5,10,1]),state=x)))==2


def test_roulette():
    # Lane 0 splits, lanes 1..4 donate one uniformly. Source is the last slot.
    slots=torch.tensor([SIZE-1,0,1,2,3])
    factors=torch.ones(SIZE)
    factors[slots]=torch.tensor([.87,.2,.6,1.2,2.])
    masses=[]
    for j in range(1,5):
        s=slots.clone()
        plan=Plan(torch.tensor([0]),torch.tensor([2]),torch.tensor([0]),torch.tensor([j]),
                  torch.tensor([[i for i in range(1,5) if i!=j]]),(),torch.tensor([j-1]))
        weights=torch.ones(5)
        last=torch.arange(5)
        s[plan.dst]=s[plan.src[plan.owner]]
        transfer(weights,last,plan)
        assert s[j]==262143 and last[j]==last[0]
        v=weights*factors[s]
        assert v[j]==v[0] and v[j]*2==factors[-1]
        masses.append(torch.zeros_like(factors).scatter_add_(0,s,v)[slots])
    m=torch.stack(masses)
    assert (m.sum(1).max()-m.sum(1).min())>2
    torch.testing.assert_close(m.mean(0),factors[slots],rtol=0,atol=1.e-7)


if __name__=='__main__':
    torch.set_num_threads(1)
    test_global()
    test_roulette()
    print('POOL_LAW_OK')
