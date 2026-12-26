"""Enumerate states with/without first-action effects and a sharp negative control."""
from itertools import product
import numpy as np
import torch
from action_samples import reduce,validation
from action_stats import ratios,estimate,interval


def run():
    rows=[]
    for a,b,u,v in product([0,1],repeat=4):
        # null, first decision only, noise interaction only, later noise only
        rows.extend([[u,u,v],[a,b,b],[a^u,b^u,b^v],[u,u,v]])
    y=torch.tensor(rows)
    x=reduce(1-y,torch.tensor([0,1,4,8]*16),torch.zeros(64,dtype=torch.long),torch.zeros(64))
    np.testing.assert_allclose(ratios(x.sum(1)),[[.5,.25],[.5,0.],[0.,0.]])
    length=torch.tensor([[2,2,2],[15,3,6],[15,18,20]])
    end=torch.tensor([[0,1,1],[0,0,1],[1,0,0]])
    risk=torch.tensor([[1.,0.,0.],[.25,0.,.75],[.25,.5,.5]],dtype=torch.double)
    z=validation(end,length,torch.full((3,),8),risk)
    assert z.shape==(2,4,3,11)
    np.testing.assert_allclose(estimate(z[0,0,2]),[1.,-1.])
    np.testing.assert_allclose(estimate(z[0,0,1]),[0.,.0625])
    np.testing.assert_allclose(estimate(z[1,0,1]),[.75,-.9375])
    np.testing.assert_allclose(estimate(z[1,0,0]),[-.25,.5625])
    d=interval(['zero'],np.zeros(1),np.zeros((10000,1)))
    assert d['comparisons']['zero']['interval'] is None
    print('binary intervention, interactions, censoring and null checked')


if __name__=='__main__':
    run()
