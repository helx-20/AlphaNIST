"""Enumerate each possible assignment of unknown causes within small cells."""
import itertools
import numpy as np
from force_bounds import endpoints,partition,measure


def test():
    rng=np.random.default_rng(105212)
    for a in range(120):
        g=rng.integers(0,4,size=9)
        cell=rng.integers(0,3,size=5)
        w=rng.normal(size=9)
        w[rng.random(9)<.3]=0
        k=np.array([rng.integers(0,n+1) for n in np.bincount(g,minlength=5)])
        choices=[itertools.combinations(np.flatnonzero(g==i),v) for i,v in enumerate(k)]
        values=[]
        for z in itertools.product(*choices):
            idx=np.array(sum(z,()),int)
            values.append(np.bincount(cell[g[idx]],weights=w[idx],minlength=3))
        x=np.stack(values)
        np.testing.assert_allclose(endpoints(g,k,w,cell,3),np.stack([x.min(0),x.max(0)],1),atol=1.e-13)
    task=np.array([0,1])
    slots=np.array([0,0,0,1,1])
    safety=np.array([1,1,1,1,0])
    steps=np.array([1,2,5,10,350])
    rec=np.array([[8,3,3,3,2,1,2,3],[360,2,2,1,1,0,0,0]])
    d=dict(slot=slots,safety=safety,length=steps)
    starts=np.array([0,0,3,0,0])
    w=np.array([1.,2.,0.,1.,1.])
    scale=np.array([1.,1.,1.,0.,0.])
    z,raw=measure(d,rec,task,starts,w,scale,scale)
    np.testing.assert_array_equal(raw.sum((1,2)),[4,3])
    np.testing.assert_array_equal(z[0,:,0,1,2:],[[1,1],[0,2],[-1,1],[0,1]])
    np.testing.assert_array_equal(z[0,:,1],0)
    scale[2]=0
    z,_=measure(d,rec,task,starts,w,scale,scale)
    np.testing.assert_array_equal(z[0,:,0,1,2:],[[0,1],[0,2],[-1,0],[0,0]])
    for i,v in [(2,2),(3,2),(4,4),(5,2),(6,3),(7,2)]:
        bad=rec.copy()
        bad[0,i]=v
        try:
            partition(slots,safety,steps,bad,task)
        except AssertionError:
            pass
        else:
            raise AssertionError(i)
    print('CONTACT_ORDER_OK 120 signed checks and late, replay, and ledger cases')


if __name__=='__main__':
    test()
