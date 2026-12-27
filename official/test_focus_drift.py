"""Enumerate special cases for normalizer/weight/scale attribution and signed projections."""
import torch
import numpy as np
from focus_drift import decomposition,metrics,windows


def test():
    torch.set_num_threads(2)
    torch.manual_seed(8890)
    n=100
    x=torch.randn(n,8,dtype=torch.double)*5.
    y=x*.7
    s=torch.ones(8,dtype=torch.double)
    z=s*3.
    for i,args in enumerate([((x,s),(y,s),x,y),((x,s),(y,s),y,x),((x,s),(x,z),x,x)]):
        delta,parts=decomposition(*args)
        np.testing.assert_allclose(parts['share'],np.eye(3)[i],atol=1.e-10)
        assert abs(sum(parts['joint_share'])-1)<1.e-10
    u=torch.randn(n,8,dtype=torch.double)*.02
    q=metrics((x,s),(y,z),x,y,u,u,-u,-u,torch.arange(n)%5)
    assert abs(q['interaction'][0])<1.e-13
    assert abs(q['interaction'][1]-q['angles']['current']['dot']+q['angles']['initial']['dot'])<1.e-12
    for raw in (b'',b'AUDIT 32 [0,1,0,1,0] lr .3'):
        try: windows(raw)
        except AssertionError: pass
        else: raise AssertionError('missing window')
    print('PASS three pure effects, signed advice changes and invalid windows')


if __name__=='__main__':
    test()
