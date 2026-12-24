"""Enumerate all choices and check duration accounting on exact reset boundaries."""
from itertools import product
import numpy as np
from renew_binary import ledger,moments,finish,W


def examples():
    w=np.array([.125,2,1,1.1,.3,1.5])
    flags=np.array([[0,1],[1,1],[0,0],[1,0],[1,0],[1,1]])
    split=np.array([True,True,True,True,True,False])
    x=flags.mean(1)
    v=finish(moments(w,split,x,np.ones(6)*21,split*8.,split*6))
    outcomes=np.array([[v[i] for v,i in zip(flags,k,strict=True)] for k in product((0,1),repeat=len(w))])
    for key,den in [('normalized',w.sum()),('plain',len(w))]:
        d=v[key]
        score=outcomes@w/den
        np.testing.assert_allclose(d['coin'],np.var(score))
        np.testing.assert_allclose(d['mean'],np.mean(score))
        assert np.isclose(
            d['cost_adjusted'],(1+v['overhead'])*d['paired']/d['single']-1)
        residual=w*(outcomes if key=='plain' else outcomes-d['mean'])
        energy=(residual**2).sum(1).mean()
        if key=='plain':
            energy-=len(w)*d['mean']**2
        np.testing.assert_allclose(energy/den**2,d['single'])
    np.testing.assert_allclose(v['actual_copy'],30.)
    np.testing.assert_allclose(v['extra'],40.)


def bounds():
    # Root zero matures exactly at the last available step. Destination lane 1 resets at the fork.
    end=350
    at=np.sort(np.r_[np.arange(W),32*W+1,39*W+1,350*W+np.arange(W)])
    slots=np.zeros(len(at),int)
    w=np.ones(len(at),np.float32)
    logs=np.array([[32,0,1,0,0,0,0,32,w[0].view(np.int32),0,0]],dtype=np.int64)
    failed=np.array([[38*W+1,0,0,1,.5,0,0],[349*W+2,2,0,0,1,0,0]])
    def run(z):
        return ledger(at,slots,w,np.zeros(1,int),logs,z,end)
    val=run(failed)
    assert len(val['at'])==W and val['extra'].sum()==162.5 and val['actual'].sum()==7
    assert val['label'][0]==.5 and val['label'][2]==1 and val['label'].sum()==1.5
    assert val['single'][0]==194.5
    for i,j in [(0,1),(1,2),(4,.6)]:
        change=failed.copy()
        change[0,i]=j
        try:run(change)
        except AssertionError:pass
        else:raise AssertionError('wrong endpoint accepted')


if __name__=='__main__':
    examples()
    bounds()
    print('binary coin, centered weights, endpoint swap and exact horizon passed')
