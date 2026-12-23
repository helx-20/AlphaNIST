"""Unequal task sizes, pure margin changes, interactions and changing tables."""
import numpy as np
from uniform_factor import pieces, ratios, reduce


def test():
    t=np.array([0,0,1,1,1])
    h=np.array([[8]*5,[8,0,0,0,0],[0,0,8,0,0]])
    q=np.array([.45,.15,.20,.10,.10])
    arms=ratios(t,q)
    np.testing.assert_allclose(arms[1]/5,[.30,.30,2/15,2/15,2/15])
    np.testing.assert_allclose(arms[2]/5,[.30,.10,.30,.15,.15])
    a=pieces(t,q,h)
    n=reduce(a)
    np.testing.assert_allclose(np.array(n['rates'])[:,0],[.4,13/30,.6,.65])
    np.testing.assert_allclose(n['difference']['cross'][0],1/60)
    np.testing.assert_allclose(n['difference']['average_mix'][0],1/24)
    np.testing.assert_allclose(n['difference']['average_within'][0],5/24)
    np.testing.assert_allclose(n['by_task']['total'][0],[.25,0.],atol=1.e-14)
    # No effect from changing the other factor.
    for law,key in ((arms[1],'average_within'),(arms[2],'average_mix')):
        z=reduce(pieces(t,law/5,h))['difference']
        for k in ('cross',key):
            np.testing.assert_allclose(z[k],0,atol=1.e-14)
    alt=q[[1,0,2,3,4]]
    b=pieces(t,alt,h)
    assert reduce(b)['difference']['cross'][0]<0
    # Vary observations and weights jointly. Compute the direct per-draw reference.
    h2=h.copy()
    h2[:,0]*=3
    both=reduce(a+pieces(t,alt,h2))
    for i,(x,y) in enumerate(zip(arms,ratios(t,alt),strict=True)):
        seq=np.concatenate((np.repeat(x,h[0]),np.repeat(y,h2[0])))
        f=np.concatenate([np.repeat((h[1]+h[2])>0,v[0]) for v in (h,h2)])
        np.testing.assert_allclose(both['rates'][i][0],np.average(f,weights=seq))
    for wrong in ([.2,.2,.1,.4,.2],[.4,0,.1,.2,.3]):
        try:
            ratios(t,np.array(wrong))
        except AssertionError:
            continue
        raise AssertionError('invalid distribution accepted')


if __name__=='__main__':
    test()
    print('PASS unequal counts, two orders, interactions, table changes and invalid probabilities')
