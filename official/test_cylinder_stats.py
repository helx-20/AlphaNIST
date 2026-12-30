"""Dimension, sign, indexing and episode tests for the supplementary cylinder diagnostic."""
import numpy as np
from cylinder_stats import summarize,rolling


def main():
    t=np.arange(1,376)
    rng=np.random.default_rng(4392)
    for j in range(120):
        com=np.zeros((len(t),9))
        theta=rng.uniform(-np.pi,np.pi,size=len(t))
        sx=rng.uniform(.2,50,size=len(t))
        height=rng.uniform(3.,5.,size=len(t))
        com[:,2]=height/1000
        com[:,3:5]=np.stack((np.cos(theta),np.sin(theta)),axis=1)*sx[:,None]/1000
        ratio=rng.uniform(-1.,1.)
        com[:,6]=-com[:,4]*250*(1+ratio)
        com[:,7]=com[:,3]*250*(1+ratio)
        # Angular speed about z has no effect at a point directly below the center.
        com[:,8]=rng.normal(size=len(t))*80.
        used,err,frac=rolling(com,t)
        valid=(height>=3.5)&(height<=4.5)&(t>=25)&(t<=100)&(sx>=1.)
        np.testing.assert_array_equal(used,valid)
        np.testing.assert_allclose(err,sx[used]*abs(ratio),atol=1e-10)
        np.testing.assert_allclose(frac,abs(ratio),atol=1e-10)
    lengths=np.array([1,24,25,26,100,375])
    x=np.zeros((lengths.sum(),21))
    x[:,12]=.040
    x[lengths.cumsum()[:-1]-1,12]=-.001
    frame=np.zeros((len(x),9))
    frame[:,2]=.004
    frame[:,3]=-.01
    frame[:,7]=-2.5
    init=np.zeros((len(lengths),13))
    y=np.zeros((len(lengths),6),bool)
    y[:-1,3]=True
    y[-1,5]=True
    x[:,8]=.200
    init[:,6]=.300
    s=summarize(dict(path=x,com=frame,start=init),lengths,y,np.array([2,2,2,2,2,4]))
    assert s['negative']==5 and s['counts']==[0,0,5,0,1]
    assert s['within']==s['small']==s['clock']==155
    assert s['far']==6 and s['over20']==2 and s['first25']==4
    assert s['lanes']==4 and s['cross_tick']==[1,25,100]
    print('120 angular checks and six unequal histories passed')


if __name__=='__main__':
    main()
