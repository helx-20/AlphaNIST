"""Directly enumerate the two action outcomes, release coins and high-score fork."""
import itertools
import numpy as np


def spread(x,p):
    p=np.asarray(p,dtype=float)
    y=np.asarray(x,dtype=float)
    np.testing.assert_allclose(p.sum(),1.)
    mean=p@y
    var=p@((y-mean)**2).sum(1)
    return mean,var


def exact(m,r):
    pair,solo,full,both,prob=[],[],[],[],[]
    for a,b,c,d,u,v in itertools.product((-1,1),repeat=6):
        x,y,z=m+np.array([a,b,c])[:,None]*r
        z2=m[2]+d*r[2]
        prob.append(1./64)
        merged=2*(x if u==1 else y)
        full.append(x+y+z)
        pair.append(merged+z)
        solo.append((1+u)*x+(1+v)*y+z)
        both.append(merged+(z+z2)/2)
    mean,base=spread(full,prob)
    first,second,third=(spread(z,prob) for z in [pair,solo,both])
    for w in [first,second,third]:
        np.testing.assert_allclose(w[0],mean,atol=1.e-12)
    diff=np.square(m[0]-m[1]).sum()
    i,j,h=np.square(r).sum(1)
    np.testing.assert_allclose([base,first[1]-base,second[1]-first[1],base-third[1]],
        [i+j+h,i+j+diff,2*(m[0]@m[1]),h/2-i-j-diff],atol=1.e-11)
    return base-third[1]


if __name__=='__main__':
    rng=np.random.default_rng(97111)
    for k in range(50):
        exact(rng.normal(size=(3,8)),rng.normal(size=(3,8)))
    for diff,answer in [(0,3),(2,-1)]:
        gain=exact(np.array([[diff],[0],[3]]),np.sqrt([[1],[1],[10]]))
        np.testing.assert_allclose(gain,answer)
    print('52 exhaustive pair and split checks passed')
