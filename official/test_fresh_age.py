import numpy as np
from fresh_age import group_lengths,summarize
from fresh_incidence import reach,delta,split


def test():
    # Two lanes, including an episode that closes outside the set of eligible starts.
    k=np.array([0,1,2*32,2*33+1,2*350,2*383+1])
    p=np.array([0,0,32,0,0,0])
    d=dict(end=np.array([2*32+1,2*349,2*382+1]),length=np.array([33,318,350]),prior=p[1:4])
    length=group_lengths(k,k//2,p,np.arange(1,4),d,2,4)
    assert length.tolist()==[32,33,318,350]
    count=np.bincount(k//2)
    h,b=summarize(k[:4]//2,np.zeros(4,int),np.ones(4,int),length,np.array([0,3,0,4]),
                  np.array([1.,2.,0.,.25]),count)
    assert np.array_equal(b[0,0,1],[3.,2.,1.])
    assert np.array_equal(b[2,0,1],[1.75,1.25,1.])
    assert np.array_equal(reach(h[2,0])[[31,32,33,349]],[1.75,1.25,.25,.25])
    z=delta([1,2,3,0],[0,2,4,8],[1,2,6,0],[0,4,8,8])
    np.testing.assert_allclose(z,[-2.5,1.5,-7])
    # All surviving episodes switch failure timing, not their cumulative late risk.
    m=np.zeros((1,350,3))
    n=m.copy()
    m[0,32,1]=n[0,33,1]=4
    m[0,33,0]=n[0,33,0]=6
    u=split(m,n)
    np.testing.assert_allclose(u['cross'],0)
    assert abs(u['action'][0])>0 and abs(u['action'].sum())<1e-12
    for i in range(200):
        rng=np.random.default_rng(i)
        h=rng.integers(0,10,(2,5,350,3)).astype(float)
        h[:,0,20+i:]=0
        h[1,1,34+i:]=0
        for s,t in [(1,32),(33,350),(33,64),(65,350),(350,350)]:
            a,b=h
            y=split(a,b,s,t)
            np.testing.assert_allclose(y['net'],(a[:,s-1:t,1]-b[:,s-1:t,1]).sum())
    print('passed clocks 32/33, prior 32, excluded next reset, 1000 splits including one-sided exposure')


if __name__=='__main__':
    test()
