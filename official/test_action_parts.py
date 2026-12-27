from action_parts import per_method
import numpy as np


def test():
    for labels in ('APCEFGH','PEGIJKL'):
        rng=np.random.default_rng(891)
        c=np.zeros((3,5,7,8),dtype=int)
        c[0]=rng.integers(100,19000,size=(5,7,8))
        c[1]=20480-c[0]
        own,rel,shift=per_method(c,labels)
        for j,group in enumerate([c[0,-1],c[0,:4].sum(0),c[0].sum(0)]):
            expected=np.polyfit(np.arange(73,81),group.T,1)[0]
            np.testing.assert_allclose(own[:,j],expected,atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(rel[:,j],expected-expected[labels.index('P')],atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(shift[:,j],(group[:,4:]-group[:,:4]).mean(-1))
        c[0].fill(16000)
        c[0,-1,labels.index('P')]=16000+3*np.arange(8)
        c[0,:4,labels.index('E')]=16000-2*np.arange(8)
        c[1]=20480-c[0]
        own,rel,_=per_method(c,labels)
        np.testing.assert_allclose(rel[labels.index('E')],[-3,-8,-11],atol=1.e-9)


if __name__=='__main__':
    test()
    print('task and reference trends verified on both panels')
