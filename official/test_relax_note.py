"""Check the direction rule independently of the separate C/D performance estimates."""
import numpy as np
from relax_note import ORIGINS,STEPS,weights,verdict
from test_finish_build import rejects


def test():
    def phrase(a,b,interval):
        results={m:dict(clean=dict(net=v)) for m,v in zip(ORIGINS,(a,b),strict=True)}
        results['mean']=dict(clean=dict(interval=interval))
        return verdict(results)
    for a,b,band in ((1,-3,[-5,-1]),(1,0,[.1,2]),(1,1,[-.1,1]),(-4,-1,[-5,0])):
        assert '尚未分清' in phrase(a,b,band)
    assert '提高' in phrase(5,1,[.01,.02])
    assert '降低' in phrase(-5,-1,[-.02,-.01])
    data=np.ones((4,3,5,4))
    data[0]*=262144*STEPS/20
    data[0,2,:,:2]*=1.25
    data[0,2,:,2:]*=.75
    x=weights(data)
    assert x.shape==(3,2)
    np.testing.assert_allclose(x,[[50,62.5],[50,50],[50,50]])
    data[2,0,0,0]=0.
    rejects(weights,data)
    print('direction, boundary and denominator checks passed')


if __name__=='__main__':
    test()
