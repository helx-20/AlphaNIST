import numpy as np
import torch

from reset_noise import task_variance, reduction, position, signed


def test_sizes():
    for n,row in enumerate(task_variance(np.arange(101))):
        lo = np.arange(n)
        for j in range(5):
            probability = np.maximum(0.,np.minimum(lo+1,n*(j+1)/5)-np.maximum(lo,n*j/5))
            assert abs(row[j]-(probability*(1-probability)).sum())<1.e-10
    v = task_variance(np.array([0,1,5,7]))
    np.testing.assert_allclose(v[0],0.)
    np.testing.assert_allclose(v[1],.16)
    np.testing.assert_allclose(v[2],0.)
    assert abs(v[3,1]-.4)<1.e-12


def test_positions():
    cells = np.array([4,1,0,6,5])
    q = np.array([.25,.02,.03,.6,.1])
    ix = np.argsort(cells%5,kind='stable')
    order = np.array([4,2,3,1,0])
    u = (np.arange(1000)+.5)/1000
    cdf = q[ix].cumsum()
    slot = ix[np.searchsorted(cdf,u,side='right')]
    v = position(slot,u,cells,q,cdf,order)
    np.testing.assert_allclose(np.sort(v),u)
    np.testing.assert_array_equal(slot,order[np.searchsorted(q[order].cumsum(),v,side='right')])
    assert np.bincount(slot).max()==600


def test_estimator():
    a = np.repeat((np.arange(20)+.5)/20,2)
    halves = np.arange(40)%2==0
    x = np.column_stack((np.ones(40),a>.5,np.tile([1,1,0,0],10)))
    np.testing.assert_allclose(reduction(a,x,np.array([0]+[2]*20),halves),[0,10,0])
    np.testing.assert_allclose(reduction(a,x,np.ones(40,dtype=int),halves),0)
    y = x.copy()
    y[~halves,1] = 1-y[~halves,1]
    assert reduction(a,y,np.full(20,2),halves)[1]==-10


def test_sums():
    d=torch.zeros(2,3,32,3)
    d[:,1]=torch.arange(192).reshape(2,32,3).float()-70
    y=d[:,1].reshape(64,3).numpy()
    r=np.array([[12,1,0,12],[35,0,0,35],[64,0,0,29],[64,1,0,52],[64,2,0,64],[64,2,0,0]])
    np.testing.assert_allclose(signed(d,r,2),
        [y[:12,1].sum(),y[:35,0].sum(),y[35:,0].sum(),y[12:,1].sum(),y[:,2].sum(),0])


if __name__=='__main__':
    test_sizes()
    test_positions()
    test_estimator()
    test_sums()
    print('RESET_NOISE_OK')
