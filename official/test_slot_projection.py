"""Exact examples under uniform draws and a deliberately unequal two-rank case."""
import numpy as np
import torch
from slot_projection import CAUSES,factors,moments,report


def check():
    cells=torch.arange(10)
    counts=torch.zeros((10,8),dtype=torch.long)
    names,ratios,p=factors(cells,counts)
    np.testing.assert_allclose(ratios,1.)
    counts[:,:2]=torch.tensor([2200,100])
    counts[:5,2:4]=20
    counts[0,4]=counts[0,6]=20
    names,ratios,p=factors(cells,counts)
    assert ratios[1,0]>1. and ratios[5,0]==1.
    assert ratios.min()>=.5-1.e-12
    np.testing.assert_allclose((p*ratios).sum(1),1.)
    np.testing.assert_allclose((p*ratios).reshape(len(names),2,5).sum(1),.2)
    y=np.repeat([[1.,0.],[0.,1.]],2,axis=0)
    y=np.c_[y,y]
    # In the second rank the same proposal favors cheap successes.
    assert y.shape==(4,len(CAUSES))
    r=np.array([[1,1,1,1],[1.5,1.5,.5,.5]],dtype=float)
    x=moments(r,np.full(4,100.),y)
    z=moments(r,np.array([20,20,100,100]),1.-y)
    combined=report([x,z],['uniform','other'])
    assert abs(combined['uniform']['safety']['ess_ratio']-1.)<1.e-12
    data=combined['other']['safety']
    assert abs(data['first']-(50+125)/2)<1.e-11
    assert abs(data['second']-(50/1.5+125/.5)/2)<1.e-11
    assert abs(data['ess']-data['first']**2/data['second'])<1.e-11
    assert abs(data['raw']-(75+62.5)/2)<1.e-11
    avg=(report([x],['uniform','other'])['other']['safety']['ess']+
         report([z],['uniform','other'])['other']['safety']['ess'])/2
    assert avg>data['ess']
    from slot_projection import delete_one,uncertainty
    a=delete_one(r,np.full(4,100.),y,np.arange(4))
    b=delete_one(r,np.array([20,20,100,100]),1.-y,np.arange(4))
    for i in range(4):
        mask=np.arange(4)!=i
        brute=moments(r[:,mask],np.full(3,100.),y[mask])
        for k in ('raw','mass','second'):
            np.testing.assert_allclose(brute[k],a[k][:,i])
    uncertainty([x,z],[a,b],['uniform','other'],combined)
    assert combined['uniform']['safety']['ess_interval']==[1.,1.]
    assert data['ess_interval'][0]<data['ess_ratio']<data['ess_interval'][1]


if __name__=='__main__':
    check()
    print('SLOT_PROJECTION_OK')
