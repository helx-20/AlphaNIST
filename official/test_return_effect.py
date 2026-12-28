"""Check the 30 source columns, 24 signed contrasts and joint draws."""
import numpy as np
from return_effect import CODES,PAIRS,LEVELS,analyze,contrasts


def check():
    assert CODES==('P','M','D','PR','MR','DR')
    mat=np.eye(30)
    y=contrasts(mat)
    for lev,m in zip(LEVELS,[[.25,.25,.25,.25,0],[0,0,0,1,0],[0,0,0,0,1],[0,0,0,-1,1]],strict=True):
        for a,b in PAIRS:
            key=f'{lev}_{a}_{b}'
            w=np.array([(j==a)*1.-(j==b)*1. for j in CODES])
            np.testing.assert_array_equal(y[key],np.kron(m,w))
            w[:3]=-w[3:]
            np.testing.assert_array_equal(y[key+'_effect'],np.kron(m,w))
    z=np.random.default_rng(0).integers(0,3,size=(5,5,11,30))
    s=np.broadcast_to(np.arange(11)%5,z.shape[:-1])
    out=analyze(z,s,100)
    assert out['slots']==125 and out['trials']==275
    assert out['family']==24 and 0<out['critical']<6
    for k,r in out['items'].items():
        g=(z==0).astype(float)@y[k]
        assert abs(r['pp']-100*g.mean())<1.e-9
        np.testing.assert_allclose(r['by_task'][0],g.sum((0,2)),rtol=0,atol=1.e-10)
    for q in (z[...,:-1],z+1,z.astype(float)):
        try:
            analyze(q,s,100)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid input accepted')


if __name__=='__main__':
    check()
    print('recovery comparisons and interactions checked')
