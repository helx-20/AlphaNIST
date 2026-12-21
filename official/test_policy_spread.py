"""Check the joint arm exceedance probability and gripper sign separately."""
import math
import torch
from policy_spread import probabilities,crossing


def test():
    torch.set_num_threads(2)
    x=torch.zeros(3,8,dtype=torch.float64)
    s=torch.ones(8,dtype=torch.float64)
    caps=torch.ones(7,dtype=torch.float64)
    y=x.clone()
    y[1,-1]=1.
    y[2,:7]=1.
    p,flip=probabilities(y,s,caps)
    a=math.erf(1/math.sqrt(2))
    b=math.erf(2/math.sqrt(2))/2
    torch.testing.assert_close(p,torch.tensor([1-a**7,1-a**7,1-b**7],dtype=p.dtype))
    torch.testing.assert_close(flip,torch.tensor([.5,(1-a)/2,.5],dtype=p.dtype))
    # Fixed-seed Monte Carlo check for a nonsymmetric example.
    x=torch.linspace(-1.,2.,24,dtype=torch.float64).view(3,8)
    t=torch.linspace(.1,1.4,8,dtype=torch.float64)
    caps=torch.linspace(.8,2.7,7,dtype=torch.float64)
    p,flip=probabilities(x,t,caps)
    g=torch.Generator().manual_seed(9)
    draw=x+t*torch.randn(80000,3,8,generator=g,dtype=x.dtype)
    observed=(draw[:,:,:7].abs()>caps).any(-1).double().mean(0)
    signs=(draw[:,:,7]*x[:,7]<0).double().mean(0)
    torch.testing.assert_close(p,observed,atol=.008,rtol=0)
    torch.testing.assert_close(flip,signs,atol=.008,rtol=0)
    w=crossing((x,t),(x,s),{'a':torch.ones(3,dtype=torch.bool)})
    assert w['old']==w['mean_only'] and w['new']==w['std_only']
    assert w['new']!=w['old']


if __name__=='__main__':
    test()
    print('PASS')
