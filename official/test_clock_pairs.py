"""Explicit action-level causes, same-trial transition directions, and joint resampling checks."""
import numpy as np
from clock_pairs import result,analyze,mean_and_flips,flags,transition,ARMS,PAIRS,NAMES
from clock_path import timings,MODES

rng=np.random.default_rng(718)
for arm,n in zip(ARMS,[1500,6000,12000],strict=True):
    p,k=timings(arm)
    assert k==[n,12000,0,0] and p*n==15.
n=np.array([1,3,1,375,375,375,375,3,1,375])
y=np.zeros((len(n),6),bool)
y[:,5]=n==375
y[[2,3,4,5,8],2]=True
y[[0,4,9],4]=True
y[[1,3],1]=True
y[[5,7,8],3]=True
np.testing.assert_array_equal(result(y,n),[0,3,1,2,2,2,4,3,1,0])
x,z=np.indices((5,5)).reshape(2,-1)
np.testing.assert_array_equal(transition(x,z),np.ones((5,5)))
assert mean_and_flips(x,z).sum(0).tolist()==[5.,5.,5.,5.,20.,8.]
g=np.repeat(np.arange(25),60)
u=3*(np.arange(len(g))//3)
runs={a+j:rng.integers(0,5,len(g)) for a in ARMS for j in '12'}
b=analyze(runs,u,g,500)
assert b['stats']['units']==500 and b['family']==18
for a,t in PAIRS:
    for i in range(5):
        for j in range(5):
            want=sum(((runs[t+l]==i)&(runs[a+l]==j)).sum() for l in '12')/2.
            assert b['comparisons'][a+t]['matrix'][i,j]==want
    for i,metric in enumerate(NAMES):
        v=mean_and_flips(runs[a+'1'],runs[a+'2'])[:,i]-mean_and_flips(runs[t+'1'],runs[t+'2'])[:,i]
        d=b['items'][a+t+'_'+metric]
        assert d['diff']==v.sum()
        part=(v.reshape(25,20,3).sum(2)-3*v.reshape(25,60).mean(1)[:,None]).ravel()
        np.testing.assert_allclose(d['se'],np.linalg.norm(part))
same={k:runs['a1'] for k in runs}
b=analyze(same,u,g,500)
assert not b['stats']['variable'] and all(p['interval'] is None for p in b['items'].values())
print('Three clocks, 10 terminal cases, 75 matrix entries, 18 cluster scales and 18 degenerate contrasts passed')
