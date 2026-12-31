"""Enumerate every candidate interval, including returns, breaks, and distinct troughs."""
import numpy as np
from lift_motion import rise,run_motion


def exact(g,r,h,L,k):
    a=0.
    for i in range(len(g)):
        for j in range(i+k-1,len(g)):
            if np.max(g[i:j+1])<=L:
                a=max(a,min(r[j]-r[i],h[j]-h[i]))
    return a


def main():
    rng=np.random.default_rng(120871)
    n=0
    for b in (1,4,5,8,13,24):
        for trial in range(35):
            z=rng.integers(0,9,(3,b))
            g,r,h=z
            for k in (2,5,7):
                for L in (3,6,8):
                    a=rise(g,r,h,L,k)
                    target=exact(g,r,h,L,k)
                    assert a['mm']==target
                    if target:
                        i,j=a['a']-1,a['b']-1
                        assert j-i+1>=k and (g[i:j+1]<=L).all()
                        assert min(r[j]-r[i],h[j]-h[i])==target
                    else:assert a['a'] is a['b'] is None
                    n+=1
    g=np.zeros(5)
    assert rise(g,np.array([40,0,0,0,40]),np.array([0,40,0,0,40]),25)['mm']==0
    assert rise(g,g,g,25)['longest']==5
    g[2]=26
    assert rise(g,g,g,25)['longest']==2
    p=np.zeros((20,21),np.float32)
    p[:5,14]=p[:5,20]=np.linspace(0,.020,5)
    ini=np.zeros(13,np.float32)
    assert np.isclose(run_motion(p,ini)['rise'][2]['mm'],20)
    p[2,9]=.026
    assert run_motion(p,ini)['rise'][2]['mm']==0
    print(n,'interval enumerations and disjoint reference tests passed')


if __name__=='__main__':
    main()
