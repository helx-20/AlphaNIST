"""Check the four-cut integral against independent numerical quadrature."""
import numpy as np
from hundred_distance import clipped,distance


def check():
    z,weight=np.polynomial.legendre.leggauss(56)
    def quad(x,p,y,q,b):
        edges=[-11.,11.]
        for m,t in [(x,p),(y,q)]:
            for s in (-b,b):
                cut=(s-m)/t
                if abs(cut)<11.:
                    edges.append(cut)
        edges.sort()
        out=0.
        for a,c in zip(edges,edges[1:]):
            v=(a+c)*.5+z*(c-a)*.5
            diff=np.clip(x+p*v,-b,b)-np.clip(y+q*v,-b,b)
            out+=(c-a)*.5*np.dot(weight,np.exp(-v*v/2)*diff**2)/np.sqrt(2*np.pi)
        return out
    rng=np.random.default_rng(103100)
    examples=[(1,.5,1,.5,1),(1,.5,-1,.5,1),(-31,.2,10,.1,.5),(.1,1.,.2,2.,4.),
              (0,.02,0.,.03,1.),(0,1.,1.,1.,.5),(0,1.,.1,.9,1.)]
    for _ in range(480):
        x,y=rng.normal(size=2)
        p,q,b=10.**rng.uniform(-1.5,1.,size=3)
        examples.append((x,p,y,q,b))
    values=clipped(*np.array(examples).T)
    np.testing.assert_allclose(values,[quad(*v) for v in examples],rtol=1.e-9,atol=2.e-12)
    x,y=rng.normal(size=(2,181,8))
    p,q=rng.uniform(.03,.5,size=(2,8))
    b=np.full(7,.85)
    a=distance(x,p,y,q,p,b)
    d=distance(y,q,x,p,p,b)
    np.testing.assert_allclose(a['capped2'],d['capped2'])
    assert distance(x,p,x,p,p,b)['capped']==0
    assert a['capped']<=a['raw']
    np.testing.assert_allclose(a['noise']**2+a['mean']**2,a['raw']**2)
    np.testing.assert_allclose(a['arm']**2*7+a['grip']**2,a['capped']**2*8)
    print('Checked 487 Gaussian clip pairs, shared boundaries, contraction, symmetry, split arm and gripper')


if __name__=='__main__':
    check()
