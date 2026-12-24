import numpy as np
from fork_calibrate import STEP,GAIN,CELLS,partitions,fit,predict,bins
from fork_price import top,curve


def test():
    ids=np.arange(4000,4064)
    for i in range(4):
        assert np.array_equal(np.bincount(partitions(ids[ids%4==i])),np.full(4,4))
    x=np.array([(g,d) for g in [45.,*GAIN] for d in [2.,*STEP]])
    np.testing.assert_array_equal(bins(x),np.arange(CELLS))
    y=x*np.array([.5,2.])
    fit1=fit(x,y)
    z,count=predict(x,fit1)
    np.testing.assert_allclose(y,z)
    assert (count==1).all()
    y[0,0]=-2.e3
    fit2=fit(x[:-1],y[:-1],1)
    z,count=predict(x,fit2)
    assert z[0,0]==0 and count[-1]==0
    np.testing.assert_allclose(z[-1],np.asarray(fit2['total'])*x[-1])
    np.testing.assert_array_equal(top(np.array([-2.,0.,3.,3.]),3),[2,3])
    # A price that charges for all extra steps can select fewer than the quota.
    checks=curve([(np.array([.2,.11]),np.array([.1,.01]))],2)
    assert checks['fixed']==1. and abs(checks['bound']-1.)<1.e-12
    print('fold, band, negative, fallback, empty checks passed')


if __name__=='__main__':
    test()
