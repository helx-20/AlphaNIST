"""Exhaustive outcome quadruples and explicit slot resampling on unequal repeats."""
import itertools
import numpy as np
from order_outcomes import compare,features,joint,PAIRS,SEED


def main():
    pairs=np.asarray(list(itertools.product(range(5),repeat=4))).reshape(1,1,-1,4)
    a=pairs[...,:2]
    b=pairs[...,2:]
    diff,stats=compare(a,b)
    u=l=0
    for x,y,z in zip(a[0,0],b[0,0],diff[0,0],strict=True):
        saved=sum(i==0 and j!=0 for i in x for j in y)/4
        lost=sum(j==0 and i!=0 for i in x for j in y)/4
        assert z[0]==saved-lost and z[:3].sum()==0
        u+=saved
        l+=lost
        assert z[3]==int((x[0]==0)!=(x[1]==0))-int((y[0]==0)!=(y[1]==0))
    assert u==stats['rescued'] and l==stats['lost']
    z=np.random.default_rng(123)
    keys=np.array([1,2,3,3,3,4,4,4,4,5])
    slots=np.tile(keys,(2,5,1))
    m={k:features(z.integers(0,5,size=slots.shape+(2,))) for k in 'nsd'}
    d=np.concatenate([m[a]-m[b] for a,b in PAIRS],-1)
    out=joint(d,slots,100)
    rng=np.random.default_rng(SEED)
    rows=np.zeros((100,12))
    for layer in d.reshape(-1,len(keys),12):
        for i in range(100):
            ids=np.concatenate([np.flatnonzero(keys==j+1) for j in rng.integers(0,5,size=5)])
            rows[i]+=10*layer[ids].mean(0)
    assert out['slots']==50 and out['family']==12
    assert np.allclose(rows.std(0,ddof=1),[v['se'] for v in out['items'].values()])
    assert np.allclose(d.mean((0,1,2))*100,[v['pp'] for v in out['items'].values()])
    empty=joint(np.zeros_like(d),slots,100)
    assert empty['critical'] is None and all(q['joint'] is None for q in empty['items'].values())
    print('625 quadruples, 10 paired strata, collapsed family verified')


if __name__=='__main__':
    main()
