"""Anchor lengths to real clocks, test negative savings, empty offsets and both terminal paths."""
from copy import deepcopy
import numpy as np
import torch
from cut_edges import pair,summarize,CLOCK
from cut_stats import short


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('accepted malformed contribution')


def sample(rng,n):
    steps=rng.integers(1,140,(8*n,2))
    gain=rng.uniform(-3.,400.,steps.shape)
    steps[0]=[1,2]
    use=rng.uniform(size=(len(steps),4))<.8
    offset=32-np.repeat(np.array(CLOCK),n)%32
    use[offset==16,2]=False
    panels=[dict(use=torch.tensor(m),t=t) for m,t in zip(np.split(use,8),CLOCK,strict=True)]
    bound=np.array([0,32,64])+offset[:,None]
    spent=np.minimum(steps[:,None,:],bound[:,:,None])
    rest=rng.uniform(-12.,220.,spent.shape)
    rest[(steps[:,None,:]==spent).all(2)]=0.
    inp=dict(panels=panels,steps=torch.tensor(steps),gain=torch.tensor(gain),
             spent=torch.tensor(spent,dtype=torch.int16),residual=torch.tensor(rest))
    row=np.r_[200.,11000.,500000.,90000.,3000.,(use.T@np.column_stack([steps.mean(1),gain])).ravel()]
    return inp,row


def run():
    rng=np.random.default_rng(210707)
    cases=[sample(rng,n) for n in (2,7,1,3,8,11,9,10)]
    raw=[pair(m,k) for m,k in cases]
    full=np.stack([r for _,r in cases]).reshape(4,2,17).sum(1)
    old=full.copy()
    old[:,2:4]*=1.087
    z,info=summarize(raw,old,full)
    x,ok=short(old.sum(0,keepdims=True),np.c_[full,z].sum(0,keepdims=True))
    assert ok[0]
    for j,k in enumerate(('16','32')):
        for e in range(3):
            row=info[k]['edge'][str(e+1)]
            y=x[0,6*j+2*e]
            np.testing.assert_allclose(row['relative'],y,atol=1.e-12)
            np.testing.assert_allclose(sum(np.array(p['contribution']) for p in row['offsets'].values()),y,atol=1.e-12)
            if j==0:
                assert row['offsets']['16']['full']['n']==0
    inp,vec=cases[0]
    for key in ('residual','spent'):
        d=deepcopy(inp)
        d[key][0,1,1]=3
        reject(pair,d,vec)
    d=deepcopy(inp)
    d['panels'][0]['t']+=8
    reject(pair,d,vec)
    reject(pair,inp,vec[::-1])
    print('4 offsets sum to the full difference at all three edges, both scales, empty and invalid cases passed')


if __name__=='__main__':
    run()
