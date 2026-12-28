"""Check report on a full-sized synthetic ledger and reject altered output fields."""
import copy
import numpy as np
from aim_reduced import estimate
from aim_reduced_note import render,reconcile


if __name__=='__main__':
    s=np.tile(np.arange(4096)%151,(5,5,1))
    y=np.random.default_rng(911).integers(0,3,size=s.shape+(16,))
    d=estimate(y,s,100)
    assert 'RJ45' in render(d,100)
    for path in (('counts',0,2,7),('transition',3,2,1,1),('change','net',0),
                 ('stats','items','N','joint',0),('stats','items','V','pp'),('seed',)):
        z=copy.deepcopy(d)
        r=z
        for i in path[:-1]:
            r=r[i]
        r[path[-1]]+=1
        try:
            reconcile(z,100)
        except AssertionError:
            continue
        raise ValueError(path)
    print('OK reduced-noise rendering and six tampered cases')
