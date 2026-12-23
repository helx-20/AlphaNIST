"""Check all three main contributions and both interaction orders."""
import numpy as np
from normalizer_effect import decompose,NAMES,KEYS
from test_seed_selection import reject


if __name__=='__main__':
    cube={}
    for k in KEYS:
        a,b,c=map(int,k)
        cube[k]=[2*a-b+4*c, 10*a*b+4*c*b, -3*a*b*c, a]
    v=decompose(cube)
    for key,y in zip(NAMES,[[2,5,-1,1],[-1,7,-1,0],[4,2,-1,0]],strict=True):
        np.testing.assert_allclose(v[key],y)
    inv=decompose({k:cube[f'{7-int(k,2):03b}'] for k in KEYS})
    for k in NAMES:
        np.testing.assert_allclose(inv[k],-np.array(v[k]))
    reject(lambda:decompose(dict(cube,extra=[0.]*4)))
    reject(lambda:decompose({k:v for k,v in cube.items() if k!='110'}))
    reject(lambda:decompose({**cube,'111':[float('nan')]*4}))
    print('NORMALIZER_EFFECT_OK')
