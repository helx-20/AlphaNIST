"""Enumerate centered gradients with prescribed conditional covariance and unequal costs."""
from itertools import product
import numpy as np
from pair_scope import TARGET,FIELDS,ratios,report


def run():
    rng=np.random.default_rng(76)
    for p in (0.,.1,.35,.5,.8):
        states=np.array([[-2.,1.,-.5],[2.,-1.,.5]])
        values=[]
        for scale in (np.ones(3),np.array([10.,.5,1.])):
            acc=np.zeros(3)
            for i,j,k in product(range(2),repeat=3):
                a,b,c=states[[i,j,k]]*scale+np.array([7.,-10.,-15.])
                acc+=(p if i==j else 1.-p)/4*np.array([np.sum((u-v)**2)/4
                                                        for u,v in ((a,b),(a,c),(b,c))])
            values.append(acc)
        anti,ac,bc=np.array(values).T
        orig=10*(ac+bc)
        row=np.r_[1.,100.,orig,1.,6.,anti,5.,(ac+bc)/2.,4.,ac]
        y=ratios(row)
        assert y.shape==(2,len(FIELDS))
        for r in y:
            item=dict(zip(FIELDS,r,strict=True))
            np.testing.assert_allclose(item['coverage'],.1)
            np.testing.assert_allclose(item['rho'],2*p-1.,atol=1.e-12)
            np.testing.assert_allclose(item['ideal_net'],1.-1.06*.9)
            np.testing.assert_allclose(item['net_m'],1.-1.06*(1.-.1*(1.-p)))
            np.testing.assert_allclose(item['target_gap'],.046-TARGET)
            np.testing.assert_allclose(item['target_rho'],1.-(.10+.06)/(.05*1.06))
        np.testing.assert_allclose(ratios(row*27),y,atol=1.e-12)
    data=rng.uniform(.9,1.1,(3,18,len(row)))*row
    got=report(data,reps=520)
    assert got['family']==22 and got==report(data,reps=520)
    assert got['values']['raw']['target_gap']['joint'][1]<0.
    print('Five conditional covariance ratios, cost correction, inverse targets and 22 intervals verified')


if __name__=='__main__':
    run()
