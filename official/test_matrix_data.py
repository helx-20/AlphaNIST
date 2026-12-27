"""Cross-check trajectory likelihoods and the last eligible action for a mixed-duration batch."""
import numpy as np
import torch
from sense_actor import bounded
from matrix_data import vectors,sufficient


def test():
    torch.set_num_threads(2)
    torch.manual_seed(983)
    t=torch.tensor([1,6,50,9,350,41])
    b=torch.randn(int(t.sum()),8,dtype=torch.double)*.0004
    b[0]=0.
    b[50:110]*=30.
    eps=torch.randn_like(b)
    v,lane=vectors(b,t)
    x,s=sufficient(v,eps,lane,len(t))
    assert (s.diagonal(dim1=1,dim2=2).sum(1)>.249999).any()
    a=torch.randn(8,8,dtype=b.dtype)
    a*=3/torch.linalg.matrix_norm(a,ord=2)
    for j in range(len(t)):
        select=lane==j
        u=b[select]
        cost=torch.zeros(1,dtype=torch.double)
        y=[]
        for w in u:
            z,cost=bounded(w[None],cost)
            y.append(z)
        w=torch.cat(y)
        torch.testing.assert_close(v[select],w,rtol=0.,atol=1.e-12)
        delta=w@a.T
        expected=-(eps[select]-delta).square().sum()/2+eps[select].square().sum()/2
        value=(x[j]*a).sum()-torch.trace(a@s[j]@a.T)/2
        torch.testing.assert_close(expected,value,atol=2.e-12,rtol=0.)
        assert delta.square().sum()<=2.25+1.e-12
    print('PASS causal episode budget, orientation, likelihood and per-lane resets')


if __name__=='__main__':
    test()
