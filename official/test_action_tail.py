"""Verify the analytic union, episode cutoff and random stream."""
from types import SimpleNamespace
import math
import torch
from action_tail import ActionTail,bernoulli


if __name__=='__main__':
    v=torch.ones(7,dtype=torch.double)
    q=bernoulli(v*0.,v,v)
    p=math.erfc(1./math.sqrt(2.))
    assert abs(float(q[0])-p)<1.e-13
    assert abs(float(q[-1])-(1.-(1.-p)**7))<1.e-13
    torch.testing.assert_close(bernoulli(v*2,v,v),bernoulli(-v*2,v,v))
    torch.manual_seed(45)
    a=torch.randn(3,8)
    a[:,:7]=0
    a[0,1]=2
    a[0,4]=-2
    a[2,0]=2
    model=SimpleNamespace(output_std=torch.ones(3,8),output_mean=a.clone())
    before=torch.get_rng_state()
    obs=ActionTail(torch.full((8,),.5),v,3)
    obs.add(a,model,torch.tensor([True,True,True]))
    obs.add(a,model,torch.tensor([False,True,True]))
    z=obs.finish(torch.tensor([True,True,False]),torch.tensor([1,2,2]),1)
    assert z['n']==3 and z['actual']==z['mean_only']==[0,1,0,0,1,0,0,1]
    assert z['expected'][-1]!=z['fixed_scale'][-1]
    assert torch.equal(torch.get_rng_state(),before)
    from action_tail import aggregate
    m=aggregate([dict(action_tail=z,length=[1,2],raw_over_09_10=[1,0])]*8,
                z['reference'],z['scale'],z['limit'])
    assert m['actions']==24 and m['rates']['actual'][-1]==1/3
    assert m['scale_change_pp']!=0
    print('ACTION_TAIL_OK')
