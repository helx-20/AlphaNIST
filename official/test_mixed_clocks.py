"""Small cases for multiple clocks, actual capacity and masked denominators."""
import numpy as np
from mixed_clocks import BAND,choose,quota,movement,table,ARCS

def test():
    assert BAND[31:41].tolist()==[0]+[1]*8+[0]
    assert BAND[120:130].tolist()==[0]+[4]*8+[0]
    for phase in (0,8,16,24):
        for rank in (0,1):
            for k in range(21):
                t=np.arange(1,9)*32+phase
                for mode,word in [('even',[2,2,2,2]),('tilt',[4,2,1,1])]:
                    q=np.array([quota(mode,k,x,rank) for x in t])
                    assert (q.sum(1)==k).all() and np.array_equal(q.sum(0),np.array(word)*k)
                    s=np.tile(np.array([2,0,4,1,3]),60)
                    for x,u in zip(t,q,strict=True):
                        loc,req=choose(mode,s,k,x,rank)
                        assert req==u.tolist() and len(loc)==k
                        for j in range(1,5):
                            assert np.array_equal(loc[s[loc]==j],np.flatnonzero(s==j)[:req[j-1]])
        for t in range(32,32*10,32):
            assert np.array_equal(np.sum([quota('tilt',20,t+phase,j) for j in (0,1)],0),[20,10,5,5])
    # A survivor can be seen at most once per band regardless of reset phase.
    for first in range(8):
        ages=np.arange(first,350,8)
        assert np.bincount(BAND[ages],minlength=5)[1:].tolist()==[1]*4
    g=np.array([0,1,1,1,1,1,1,1,1,1,1,1,1])
    assert len(choose('tilt',g,20,32,0)[0])==10
    assert len(choose('even',g,20,32,0)[0])==5
    assert choose('windows',g,1,32,0)[0].tolist()==[1]
    assert choose('head',g,1,32,0)[0].tolist()==[0]
    a=np.array([32,66,0,32,55,0])
    b=np.array([32,0,48,64,40,0])
    keep=np.ones(6,bool)
    assert movement(a,b,keep)==[1]*5
    keep[1]=False
    counts,hist,i,record=table(a,keep,np.array([1,1,1,0,2,2]),a+[1,20,0,6,10,0],np.ones(6))
    assert counts==[3,17,1,1,1,1,3.,1.,1.]
    assert hist[32]==2 and hist[55]==1 and sum(hist)==3

if __name__=='__main__':
    test()
    print('Phase and rank rotation, 21 capacities, lifetime, overlap and leakage checks OK')
