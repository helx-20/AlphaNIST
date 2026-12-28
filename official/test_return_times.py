"""Inclusive cutoffs, strict safety priority, both additive decompositions and clustered uncertainty."""
import numpy as np
from return_times import inspect,classify,table,PAIRS,FIELDS


def test():
    z=classify(np.array([0,1,1,1,1,1,1,2]),np.array([1,1,8,9,32,33,375,375]))
    assert z.tolist()==[0,1,1,2,2,3,3,4]
    for x in range(5):
        for y in range(5):
            for b in range(5):
                v=table(np.array([x]),np.array([y]),np.array([b]))[0]
                assert v[:4].sum()==v[4:].sum()==int(x==0)-int(y==0)
                assert v[4 if b==0 else 5]==0
                for i in range(4):
                    assert v[i]==int(y==i+1)-int(x==i+1)
    g=np.random.default_rng(123)
    slots=g.integers(0,9,(5,5,25))
    base=g.integers(0,5,slots.shape)
    y=g.integers(0,5,(*slots.shape,4,6))
    data=inspect(y,base,slots,100)
    assert data['family']==18 and data['trials']==slots.size
    for j,p in enumerate(PAIRS):
        inc=(y[...,j+3]==0).astype(int)-(y[...,j]==0)
        r=np.array([data['items'][p+'_'+k]['pp'] for k in FIELDS])
        assert abs(r[:4].sum()-100*inc.mean())<1.e-10
        assert abs(r[-1]-100*(inc*(base[...,None]==0)).mean())<1.e-10
        assert abs(r[-2]-100*(inc*(base[...,None]>0)).mean())<1.e-10
    print('RETURN_TIMES_OK 125 transitions, 18 contrasts')


if __name__=='__main__':
    test()
