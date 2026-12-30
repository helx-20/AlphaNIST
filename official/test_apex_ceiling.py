"""Check oracle denominators and held-out choices against a loop over every slot."""
import numpy as np
from apex_ceiling import bounds,RATES
rng=np.random.default_rng(2357)
for j in range(36):
    slots=rng.integers(0,6,size=(5,5,19))
    g=rng.integers(0,6,size=(*slots.shape,4))
    g[rng.random(g.shape)<j/36]=0
    if j==0:
        g[:]=1
    if j==1:
        g[:]=0
    v=bounds(g,slots)
    t=v['totals']
    z=(g>0)
    assert t['oracles'][0]==min(z.sum((0,1,2)))
    assert t['oracles'][1]==sum(min(a) for a in z.sum((0,2)))
    assert t['oracles'][3]==np.all(z,axis=-1).sum()
    assert t['oracles'][2]==sum(min(z[i,k][s==slots[i,k]].sum(0))
                                 for i in range(5) for k in range(5) for s in set(slots[i,k]))
    assert t['slots']==sum(len(set(r)) for b in slots for r in b)
    for k,u in enumerate(v['tasks']):
        for i in range(5):
            counts=z[np.arange(5)!=i,k].sum((0,1))
            assert RATES[max(np.nonzero(counts==counts.min())[0])]==u['held'][i]
            changed=g.copy()
            changed[i,k]=rng.integers(0,6,size=changed[i,k].shape)
            assert bounds(changed,slots)['tasks'][k]['held'][i]==u['held'][i]
print('36 all-slot enumerations, 900 held-out perturbations ok')
