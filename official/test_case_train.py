"""Counterexamples for p/q exposure and exact integer bounds, including short timeouts."""
from itertools import combinations
import numpy as np
from case_train_rows import extreme,observed,TICKS,WIDTH,COLS
from case_train_join import masks


def bounds():
    rng=np.random.default_rng(119)
    for _ in range(350):
        s=rng.integers(0,6,size=rng.integers(1,17))
        w=rng.random(len(s))
        pay=rng.random(len(s))>.4
        count=np.bincount(s,minlength=6)
        n=rng.integers(0,count+1)
        lo,hi=extreme(pay,s,w,n,6)
        for j in range(len(n)):
            allways=[sum((pay*w)[list(idx)]) for idx in combinations(np.where(s==j)[0],int(n[j]))]
            np.testing.assert_allclose([lo[j],hi[j]],[min(allways),max(allways)],atol=1.e-12,rtol=0)
        low,high=extreme(~pay,s,np.ones(len(s)),n,6)
        a,b=extreme(pay,s,np.ones(len(s)),n,6)
        np.testing.assert_array_equal(a+high,n)
        np.testing.assert_array_equal(b+low,n)
    for n in (-1,2):
        try:
            extreme(np.ones(1,bool),np.array([0]),np.ones(1),np.array([n]),1)
        except AssertionError:
            continue
        raise AssertionError("bad event total")


def mini():
    import case_train_rows as live
    save=live.WIDTH,live.TICKS
    live.WIDTH=2
    live.TICKS=4
    try:
        # Slot zero ends in a first-step safety twice. The second is a retry.
        # The two-step timeout also follows a retry. A final draw has no action.
        key=np.array([[0,0],[1,1],[2,0],[4,1],[7,1],[8,1]])
        prior=np.array([0,0,100,348,0,0])
        finish=np.array([1,3,2,4,-1,-1])
        rows=np.array([[0,0,0,1,1,1.4,0],[2,2,0,1,1,.9,1],[6,4,1,0,1,.8,0]],float)
        z=np.array([[2,2,2,2,1,1,1,2],[6,2,1,0,0,0,0,1]])
        p=np.array([.5,.5])
        law=np.stack([p,[.3,.7],[.9,.1]])
        raw,allprice=observed(rows,key,prior,z,finish,law,p)
        pair=raw[:,:,0]
        assert allprice[:2,0].tolist()==[1,1]
        np.testing.assert_allclose(allprice[2:,0],[.9,1.4,.81,1.96])
        assert np.array_equal(pair[:,COLS.index('force1_low')],[0,0])
        assert np.array_equal(pair[:,COLS.index('force1_high')],[1,1])
        assert raw[1,COLS.index('timeout'),1]==1 and raw[1,COLS.index('steps'),1]==2
        assert raw[0,COLS.index('draw'),1]-raw[0,COLS.index('acted'),1]==1
        for typ in ('shift','cost','origin','omit'):
            v=rows.copy()
            if typ=='shift':
                v[-1,0]-=2
            elif typ=='cost':
                v[1,4]*=.5
            elif typ=='origin':
                v[1,1]=0
            else:
                v=v[:-1]
            try:
                observed(v,key,prior,z,finish,law,p)
            except AssertionError:
                continue
            raise AssertionError('bad ledger accepted')
    finally:
        live.WIDTH,live.TICKS=save


if __name__=='__main__':
    bounds()
    mini()
    print('OK enumerated bounds, clock boundary, unplayed draws, both reset sources')
