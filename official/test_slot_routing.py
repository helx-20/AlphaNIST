"""Small brute force checks for the per-slot bound and the leave-one-trial-out predictor."""
import itertools
import numpy as np
from slot_routing import lookup,frontier

def test():
    rng=np.random.default_rng(970248)
    for _ in range(150):
        n=rng.integers(1,21)
        slots=rng.integers(0,4,n)
        flags=rng.integers(0,2,(n,4))
        tr=rng.integers(0,3,4)
        bins,out=lookup(slots,flags,tr)
        order=lambda j:(tr[j],j)
        which=min(range(4),key=order)
        pred=[]; any_b=[];own_b=[]
        for i,s in enumerate(slots):
            group=flags[(slots==s)&(np.arange(n)!=i)]
            c=min(range(4),key=lambda j:(group[:,j].sum(),order(j)))
            pred.append(flags[i,c])
            any_b.append(flags[i].min() if group.any() else flags[i,which])
            own_b.append(flags[i].min() if group[:,which].any() else flags[i,which])
        assert out['bound_any']==sum(any_b) and out['bound_own']==sum(own_b)
        assert out['test']==sum(pred)
        assert out['fixed']==flags[:,which].sum()
        assert out['help']==((flags[:,which]==1)&(np.asarray(pred)==0)).sum()
        assert out['harm']==((flags[:,which]==0)&(np.asarray(pred)==1)).sum()
        limits=frontier(bins)
        for k in range(1,5):
            allways=(v for v in itertools.product(range(4),repeat=4) if len(set(v))<=k)
            loss=min(sum(flags[i,v[s]] for i,s in enumerate(slots)) for v in allways)
            assert limits[k-1]['minimum']==loss
        assert out['impossible']==loss
    print('150 enumeration checks passed')

if __name__=='__main__':
    test()
