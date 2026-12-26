import numpy as np
from path_approach import trace,before
from path_approach_report import features,compare


def test():
    y=np.zeros((5,5,7))
    y[:,:,6]=1.
    y[:,:,0]=.005
    y[:,:4,2]=.010
    y[:,-1,2]=.008
    y[1,-1,2]=.00801
    y[2,-1,0]=.00499
    y[3,-1,0]=.011
    y[4,-1,2]=-.009
    ids=np.ones(5,int)
    p=np.zeros((5,150))
    p[:,:35]=y.reshape(5,-1)
    hit=before(p,ids)
    assert hit.tolist()==[1,0,0,0,1]
    d=np.zeros((25,150))
    d[:,28:35]=y.reshape(-1,7)
    assert trace(d,np.arange(0,26,5),ids).tolist()==[4,-1,-1,-1,4]
    assert trace(d,np.arange(26),np.ones(25,int)).max()==-1
    rows=np.array([[0,0,10,0,0,0,-1,0,1],[0,0,9,2,4,1,-1,1,-1],
                   [1,0,10,0,0,0,-1,0,-1],[1,0,10,0,0,0,-1,0,-1]])
    x=features(rows)
    assert x.shape==(2,4,2,10)
    assert compare(x.sum(0)[:1])[0]==1.
    assert x[0,0,1,6]==1 and x[0,0,1,7]==1
    print('APPROACH two consecutive poses, threshold, reset, time and same-slot denominator')


if __name__=='__main__':
    test()
