"""Explicit permutations within each physical start. No independence assumption in reported counts."""
from itertools import permutations,product
import numpy as np
from trend_overlap import profile

rng=np.random.default_rng(73932)
for trial in range(14):
    rows=np.array([0,0,0,1,1,2,3,3])
    m=rng.integers(0,4,(len(rows),4))
    m[rng.random(m.shape)<.38]=0
    a=profile(m,rows)
    e=np.zeros(5)
    used=0
    matches=0
    left=np.zeros(3)
    right=np.zeros(3)
    for v in range(4):
        ids=np.where(rows==v)[0]
        for i in ids:
            used+=1
            if len(ids)>1 and m[i,0]:
                matches+=1
                left+=m[i,1:]!=0
                for j in ids:
                    if i!=j:
                        right+=(m[j,1:]!=0)/(len(ids)-1)
        all_perm=list(permutations(ids))
        for rr in product(all_perm,repeat=4):
            valid=(m[np.array(rr),np.arange(4)[:,None]]!=0).sum(0)
            e+=np.bincount(valid,minlength=5)/len(all_perm)**4
    assert used==len(m) and matches==a['opportunities']
    np.testing.assert_allclose(right,a['other'],atol=1e-10)
    np.testing.assert_allclose(left,a['same'])
    np.testing.assert_allclose(e,a['shuffled'],atol=1e-10)
    assert np.isclose(a['repeats'][4],(m!=0).all(1).sum())
print('14 exhaustive paired profiles passed')
