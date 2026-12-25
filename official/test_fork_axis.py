"""Check shared order, unlabeled choices, signed labels, vacancies and paired accounting."""
import numpy as np
import torch
from fork_axis_fit import response,scores
from fork_axis_hold import nomination,evidence,joint


def test():
    torch.set_num_threads(2)
    rng=np.random.default_rng(37516)
    pool=torch.arange(47,-1,-1)
    src=torch.arange(40)
    s=torch.ones((48,3),dtype=torch.double)
    s[:43,1]=-1.
    mask,z=nomination(pool,src,s)
    assert z[0].tolist()==[48,40,24,8,1,24,1,5,0]
    assert z[1].tolist()==[48,40,5,5,1,0,1,5,0]
    assert np.all(z[2]==z[0]) and not mask[:,:16].any()
    assert not mask[1].any() and not mask[3:5].any()
    raw=torch.tensor([[-1.,3.,-1.,1.]],dtype=torch.double).expand(40,4)
    d=torch.ones(40,dtype=torch.double)
    m,t=evidence(mask,raw,d,src%5,[1.,2.])
    np.testing.assert_array_equal(m[1],0.)
    np.testing.assert_array_equal(m[2,-4:],[-48.,48.,-36.,-12.])
    np.testing.assert_array_equal(t[2].sum(0),m[2,-4:])
    a=dict(columns=['full','suffix','prefix','cross'],values=[[1.,-1.,2.,0.]],reference=3.)
    r=dict(forks=[[0,1,0,1,2,3,1.,0.]],at=16,credit=dict(raw=a,adam=a),reference=dict(length=512,count=128,variance=2.))
    values,base=response(r,1)
    assert values.tolist()==[[ -1.,1.,-1.,1.]] and base.tolist()==[512.,2.,3.]
    r['at']=32
    try:
        response(r,1)
    except AssertionError:
        pass
    else:
        raise AssertionError('nonzero prefix accepted')
    x=torch.zeros((3,2),dtype=torch.double)
    p=dict(mu=x[0],sd=x[0]+1.,coef=x,scale=x[0]+1.)
    x2=dict(p,scale=torch.tensor([4.,1.],dtype=torch.double))
    v=scores(p,x2,x,torch.ones(3,dtype=torch.double),[2.,8.])
    assert torch.equal(v[:,1],v[:,2])
    try:
        scores(p,dict(x2,scale=x[0]+3.),x,x[:,0]+1.,[2.,8.])
    except AssertionError:
        pass
    else:
        raise AssertionError('different durations')
    b=[(rng.normal(size=(n,6,11)),None,None) for n in (16,32)]
    v=joint(b,500)
    assert v['items']==12 and v['critical']>0.
    expected=sum((m[:,2,-1]-m[:,1,-1]).sum() for m,_,_ in b)/(48*48)
    assert abs(v['tests']['scaled_minus_raw']['scaled_full']['value']-expected)<1.e-12
    print('AXIS_TEST_OK')


if __name__=='__main__':
    test()
