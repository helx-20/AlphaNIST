"""Physical time versus since-restart time, censored tails, normalization, stop identities."""
import numpy as np
from early_weight import segment,reduce_group,MEASURES

def test_boundaries():
    x=np.array([[0,0],[1,2],[64,1],[88,2],[90,0],[701,1]],np.int64)
    h=np.array([0,0,20,32,0,0],np.int64)
    y=np.array([[62,0,0,1,1.,.7,1],[86,64,1,1,2.,.3,1],
                [88,88,2,1,1.,.5,1],[699,1,2,0,1.5,.4,1]],float)
    def get(z=h):
        return segment(x,z,y,ticks=350,width=2,n=3)
    a=get()
    assert np.array_equal(a,segment(x.astype(np.int32),h,y,ticks=350,width=2,n=3))
    assert a.sum((0,1))[:7].tolist()==[700,4,4,3,2,3,0]
    assert a[0,:,0].tolist()==[337,0,350] and a[1,:,0].tolist()==[0,12,1]
    np.testing.assert_allclose(a.sum((0,1))[7:],[5.5,1.9,3.,1.])
    h[2]=21
    assert get().sum((0,1))[4:6].tolist()==[1,3]
    h[2]=0
    assert get()[1,:,0].sum()==1
    g=reduce_group(a,np.array([0,1,7]),np.array([2,2,1]))
    assert g.shape==(2,5,3,len(MEASURES)) and g[0,0,2,0]==337
    assert g[0,2,1,0]==350 and g[0,2,1,4]==0 and g[0,2,1,2]==1
    h[2]=341
    try:
        get()
    except AssertionError:
        return
    raise AssertionError('invalid original length was not rejected')

if __name__=='__main__':
    test_boundaries()
    print('early weight checks passed')
