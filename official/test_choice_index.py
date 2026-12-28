"""Check strictly earlier clocks, duplicate offers, and single-draw calibration."""
import numpy as np
from choice_index import history,windows,counts,compare,PROBS


def test():
    rng=np.random.default_rng(97437)
    for _ in range(200):
        size=8
        u=rng.integers(0,size,80)
        t=np.sort(rng.integers(1,26,len(u)))
        z=rng.random(len(u))<.5
        y=rng.integers(0,3,len(u))
        finish=t+rng.integers(1,7,len(u))
        n,f,g=history(u,t,z,y,finish,size,40)
        for k in range(len(u)):
            v=y[z&(u==u[k])&(finish<t[k])]
            assert n[k]==len(v) and f[k]==(v>0).sum()
            assert g[k]==(len(v) if len(v)<2 else 4 if v.min()>0 else 2 if v.max()==0 else 3)
        d=dict(id=u,draw=t,y=y,coins=z,task=np.arange(size)%5,write=np.arange(size))
        tt=counts(d,finish,finish-t,40)
        for mode,p in PROBS.items():
            delta=compare(tt['all'],p)
            w=2*(2*z.astype(int)-1)*(np.asarray(p)[g]-4)
            actual=np.array(delta['delta8']).sum((0,1))
            assert actual[1]==-w@(y>0) and actual[5]==w@(finish-t-64)
            assert np.sum(delta['reads8'])==np.sum(np.asarray(p)[g])
    # Two duplicate offers per clock, etc. The last 350 steps cannot add an opportunity.
    reset=np.array([[0,1],[1,2],[4,3],[5,3],[6,3],[7,2],[8,1],[9,1],[12,3],[13,3]],np.int64)
    d=dict(id=np.array([0,0,0]),slot=np.array([3]),draw=np.array([2,2,3]),
           coins=np.array([0,1,1],bool),prior=np.array([1]))
    finish,length,n,work=windows(reset,d,2,353)
    assert finish.tolist()==[3,3,4] and length.tolist()==[1,1,1] and n==6 and work==8
    print('History checked against 16,000 explicit offers, including duplicate and simultaneous cases')


if __name__=='__main__':
    test()
