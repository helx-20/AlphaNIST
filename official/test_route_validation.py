"""Keep repeated starts together and use the same draws even across tied policies."""
import numpy as np

from route_validation import paired, differences


def test():
    slot=np.array([1,1,2,2,3,4])
    old=np.array([0,0,1,0,2,0])
    alt=np.array([1,1,0,0,0,0])
    y=np.stack([old,alt,old,alt,alt,old,old,alt,old],axis=1)
    rows=[[(slot,y)]*5]*2
    scores,b,groups=paired(rows,1000)
    np.testing.assert_allclose(scores,4/6*100)
    assert groups==[4]*10 and np.max(np.abs(b[:,0]-b[:,1]))>0
    diff=differences(scores,b,0,True)
    assert diff[2]['interval']==[0.,0.] and diff[3]==diff[4]
    assert 'simultaneous' not in diff[1] and 'simultaneous' not in diff[-1]
    assert diff[4]['simultaneous'][0]<0<diff[4]['simultaneous'][1]
    missing=y.copy()
    missing[2,1]=-1
    newer,draws,_=paired([[(slot,missing)]*5]*2,1000)
    assert abs(newer[1]-60.)<1.e-10 and np.array_equal(draws[:,0],b[:,0])
    assert np.array_equal(draws[:,3:],b[:,3:])
    assert differences(newer,draws,0,False)[2]['interval']==[0.,0.]


if __name__=='__main__':
    test()
    print('matched starts, solver exclusions and six-level bands passed')
