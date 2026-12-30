"""Brute-force within-cell exchanges plus end-to-end checks for leave-index-out labels."""
import numpy as np
from carry_stats import classify,score,analyze,METHODS,PAIRS

rng=np.random.default_rng(4025)
for _ in range(36):
    slots=np.repeat(np.arange(8),[1,1,2,2,3,3,4,6])
    rng.shuffle(slots)
    a=rng.integers(-1,2,(len(slots),8,4))
    early=a[:,:4].sum(1)
    z,idx,n=classify(early,slots)
    after=a[:,4:].sum(1)/4
    exact=np.zeros(16)
    for i,k in enumerate(slots):
        keep=(k==slots)&(np.arange(len(slots))!=i)
        v=early[keep].sum(0)
        p=np.where(v>0,0,np.where(v<0,1,2)) if keep.any() else np.full(4,3)
        np.testing.assert_array_equal(z[i],p)
        e=early.copy()
        e[i]=100
        np.testing.assert_array_equal(classify(e,slots)[0][i],p)
        # Enumerate every possible partner slot and index in the shuffled stratum.
        ref=np.mean([after[j] for j,b in enumerate(slots) if (slots==b).sum()==1+keep.sum()],axis=0)
        for offset,vec in [(0,after[i]),(8,after[i]-ref)]:
            exact[offset:offset+4]+=(p==0)*vec
            exact[offset+4:offset+8]-=(p==1)*vec
    draws,tab,u=score(a,slots,rng,200)
    np.testing.assert_allclose(draws[0],exact/len(slots),atol=2e-14)
    assert int(u)==8 and (tab[:,3,0]==2).all() and np.isfinite(draws).all()
s=np.tile(np.array([0,0,2,5,5,7,8,8,8]),(5,5,1))
y=rng.integers(0,6,(*s.shape,8,9),dtype=np.uint8)
for i in range(2):
    out=analyze(y,s,reps=400)
    assert out['family']==16 and out['slots']==125
    if i:
        assert out==prev
    prev=out
for left,right in PAIRS:
    item=out['items'][left+'_'+right+'_to_left_switch']
    assert item['joint'] is not None and 'pp' not in item
for k in range(5):
    y[:,k]=0
out=analyze(y,s,reps=100)
assert not any(out['both'].values()) and out['critical'] is None
assert all(v['direction']=='undefined' for v in out['items'].values())
print('36 direct expectations, self-exclusion, 16 comparisons, tied panel OK')
