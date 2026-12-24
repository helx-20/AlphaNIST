import numpy as np
from cycle_analysis import paired,estimate,NAMES,KEYS


def main():
    rng=np.random.default_rng(100)
    x=np.ones((4,16,10))
    x[...,:2]=rng.uniform(10,50,(4,16,2))
    x[...,2:6]=rng.uniform(.1,.5,(4,16,4))
    x[...,6:]=rng.normal(size=(4,16,4))
    base,out=estimate(x)
    assert out.shape==(4,16,7)
    for j in range(4):
        k=(x[...,0]+x[...,j+2])*(x[...,1]-x[...,j+6])
        np.testing.assert_allclose(k,base+out[...,j])
        if j:
            np.testing.assert_allclose(out[...,j]-out[...,0],out[...,j+3])
    r=paired(x)
    assert r['defined'] and tuple(r['comparisons'])==NAMES and r['multiplier']>1
    assert tuple(r['comparisons']['all'])==KEYS
    truth=estimate(x.mean((0,1)))
    for j,k in enumerate(KEYS):
        z=r['comparisons']['all'][k]
        assert abs(z['net']-truth[1][j]/truth[0])<1.e-12
        assert abs((z['joint'][1]-z['net'])/z['se']-r['multiplier'])<1.e-12
    x[:,:,3]=x[:,:,2]
    x[:,:,7]=x[:,:,6]
    tied=paired(x,1000)
    for tag in NAMES:
        row=tied['comparisons'][tag]['mixture_minus_random']
        assert row['constant'] and row['net']==0. and 'joint' not in row
    x[0,:,1]=0
    assert not paired(x,50)['defined']
    print('35 contrasts, unequal costs, tied memberships and invalid denominators passed')


if __name__=='__main__':
    main()
