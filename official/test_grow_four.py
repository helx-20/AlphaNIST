"""Verify the four-branch ledger, boundaries and every outcome pattern."""
from itertools import combinations,product
import numpy as np
from grow_four import resolve,strata,totals,CHOICES
from functools import partial
rejects=partial(np.testing.assert_raises,AssertionError)


def test():
    w=16
    ids=np.r_[np.arange(w),9*w+2,13*w+5,14*w+1,20*w+9]
    moves=np.array([[8,1,2,3,4,6,0],[8,1,5,7,8,10,0],[8,1,9,11,12,13,0]])
    event=np.array([[8,0,8,21,4,12,.61,3]])
    ends=np.array([8*w+2,13*w+1])
    x=resolve(ids,ends,np.array([1,1]),moves,event,800,w)
    assert x['root'].tolist()==[1] and x['end'].tolist()==[[14,9,13,20]]
    assert x['failed'].tolist()==[[True,True,False,False]]
    z=strata(x,400,800,np.ones(2),np.array([.23,.33]))
    assert z['tables']['n'][0,0,1,1]==1 and z['tables']['early'][0,0,1,1].tolist()==[1,1]
    rejects(resolve,ids,ends,np.array([1,2]),moves,event,800,w)
    rejects(resolve,ids[:-1],ends,np.array([1,1]),moves,event,800,w)
    y=np.vstack([moves,[16,9,4,3,2,11,0]])
    e=np.vstack([event,[16,0,16,21,2,6,.5,1]])
    rejects(resolve,ids,ends,np.array([1,1]),y,e,800,w)
    pending=resolve(np.r_[np.arange(w),792*w+1],np.empty(0,int),np.empty(0,int),moves+np.array([792,0,0,0,0,0,0]),
                    event+np.array([792,0,0,0,0,0,0,0]),840,w)
    assert strata(pending,400,840,np.zeros(0),np.zeros(0))['last_edge']==1
    for flags in product((0,1),repeat=4):
        a=np.array(flags)
        step=np.array([3,7,11,18])
        n=np.zeros((2,4),int)
        n[a[0],a[1:].sum()]=1
        def expand(v):
            return n[:,:,None]*[v[0],v[1:].sum()]
        r=totals(dict(n=n,steps=expand(step),safety=expand(a),early=expand(a),rapid=n*0,loss=expand(a)))
        for name,choices in zip(CHOICES,([[0]],list(combinations(range(4),2)),[[0,1],[0,2],[0,3]],[[0,1,2,3]]),strict=True):
            bits=a[np.array(choices)]
            b=r['choices'][name]
            np.testing.assert_allclose([b[k] for k in ('fail','mixed','found','steps')],
                       [bits.sum(1).mean(),(bits.max(1)>bits.min(1)).mean(),bits.max(1).mean(),step[np.array(choices)].sum(1).mean()])
    print('all 16 four-way patterns, lane timing, terminal matching and censoring passed')


if __name__=='__main__':
    test()
