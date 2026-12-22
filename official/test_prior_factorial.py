"""Minimal algebra, coupling and sequence checks without rollouts."""
import numpy as np
import torch
from prior_factorial import ARMS,coupled_switch,distance,effects,issue_draws,observed


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise RuntimeError('invalid input accepted')


def test_factorial():
    slots=np.arange(20480,dtype=np.int64).reshape(5,-1)%64
    ones=np.ones_like(slots,dtype=np.uint8)
    y={name:ones*int(name in ('history','cellvar')) for name in ARMS}
    t=effects(y,slots,100)
    assert t['interaction']['macro']==dict(pp=200.,interval=[200.,200.])
    assert t['cell_minus_history']['lost']==20480
    assert t['variance_minus_history']['net']==-20480
    assert effects({k:1-v for k,v in y.items()},slots,100)['interaction']['net']==-40960
    reject(effects,{**y,'cell':2*ones},slots,100)


def test_coupling():
    a=np.array([.25,.25,.25,.25])
    b=np.array([.375,.25,.25,.125])
    laws={k:a for k in ARMS}
    laws['cellvar']=b
    hard=np.array([[0,0],[32,31],[32,1],[32,32]])
    z=distance(laws,hard,np.arange(4))['cellvar_minus_cell']
    np.testing.assert_allclose(z,[.125,.125,-.125,.375])
    np.testing.assert_allclose(distance(laws,hard,[0,3,1,2])['cellvar_minus_cell'][-1],.125)
    assert coupled_switch(a,a)==0.
    reject(coupled_switch,a,2*b)
    reject(coupled_switch,a,np.array([0.,.25,.25,.5]))
    reject(distance,laws,hard,[0,2,3,3])


def test_sequence():
    u=torch.tensor([0.,.5,.49,.5,.875],dtype=torch.float64)
    q=torch.tensor([[.25,.25,.25,.25],[.25,.375,.25,.125]],dtype=torch.float64)
    order=np.array([1,0,2,3])
    log=dict(total=5,uniforms=u,laws=q,cdf=q[:,order].cumsum(1),
             rows=torch.zeros((5,7),dtype=torch.int32))
    log['rows'][:,6]=torch.tensor([2,4,1,0,3])
    log['rows'][:,2]=torch.tensor([0,3,2,1,0])
    a=issue_draws(log,order,np.array([2,3]))
    b=(u.numpy(),np.array([1,2,1,0,2]),1)
    pair=observed(a,b,np.array([0,5,1,1]))
    assert pair==dict(first_ticket=2,end_exclusive=5,draws=3,
                      same_slot=1,same_cell=2,same_task=3)
    log['rows'][1,6]=0
    reject(issue_draws,log,order,np.array([2,3]))
    reject(observed,a,(1-b[0],b[1],1),np.arange(4))


if __name__=='__main__':
    test_factorial()
    test_coupling()
    test_sequence()
    print('CONTRASTS_OK')
