import numpy as np
import torch
from fork_quota import metrics,amounts,QUOTAS,MAX,POP,REF


def main():
    for n in (0,1,7,24,25,100):
        width=2*REF+POP
        order=torch.arange(width).flip(0)
        alive=torch.arange(width)<n
        one=torch.ones(width)
        p=dict(order=order,active=alive,p=one*.5,score=one,origin=one,estimate=one*10)
        a=np.ones((min(n,24),15))
        a[:,0]=np.arange(n-len(a),n)
        a[:,5]=3
        a[:,6]=5
        m=amounts(p,a)
        for i,q in enumerate(QUOTAS):
            assert (m[:,i]==np.array([1,2,5])*min(n,q)).all()
    x=np.r_[40.,100.,np.tile(np.outer(np.arange(1,7),[1,3,7]).ravel(),4)]
    out,q,d,g,dd,dg,thresh=metrics(x)
    assert (out[:,0,1]<0).all() and (out[:,0,1]==out[:,0,0]).all()
    np.testing.assert_allclose(out[:,:,1].sum(1),out[:,-1,0])
    np.testing.assert_allclose(thresh[0,0],100/43.)
    assert np.array_equal(out[:,:,1]<0,dg/dd>thresh)
    print('zero, insufficient eligible, precomputed tie order and finite increments checked')


if __name__=='__main__':
    main()
