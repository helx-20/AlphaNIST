"""Opposing signed trajectories, a turning point and a fixed-scale reference."""
import torch
from test_seed_selection import reject
from joint_drift import wrist,changes


if __name__=='__main__':
    x=torch.tensor([[0.,0.,1.,2.],[1.,-1.,0.,2.],[2.,-2.,1.,2.]],dtype=torch.float64)
    d=wrist(x,1.)
    assert d['change']==0 and d['negative']==d['positive']==1
    assert d['travel']==1.5 and d['mean_abs_change']==1
    assert d['all_nonzero']==3 and d['all_same']==2
    assert d['reverse']==1 and d['adjacent_nonzero']==3 and d['net_over_travel']==2/3
    assert d['last']['positive']==2 and d['last']['negative']==1
    assert wrist(x*0.,1.)['net_over_travel'] is None
    y=torch.zeros((26,4,8),dtype=x.dtype)
    y[:,:,6]=torch.arange(26)[:,None]
    s=torch.ones((26,8),dtype=x.dtype)
    s[6:,6]=.5
    v=changes(y,s)
    assert v['windows'][1]['actual'][6]==2. and v['windows'][1]['fixed'][6]==.5
    assert v['all_steps']['wrist']['all_same']==4 and v['all_steps']['wrist']['travel']==25.
    reject(lambda:changes(y,s*0.))
    reject(lambda:wrist(x[:2],1.))
    print('JOINT_DRIFT_OK')
