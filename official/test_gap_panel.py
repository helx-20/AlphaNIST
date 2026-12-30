"""Exercise exactly the six native labels present at each intermediate checkpoint."""
from itertools import combinations
import numpy as np
from gap_panel import reasons,CODES


def check():
    names=['start',*CODES]
    assert names==['start','D','DR','F','A','CR']
    rng=np.random.default_rng(93095)
    aliases=['file'+str(i) for i in range(len(names))]
    raw={n:rng.integers(0,6,size=(5,5,4096)) for n in aliases}
    panel={k:dict(clean=a==0,safety=(a>=1)&(a<=4),timeout=a==5)
           for k,a in zip(names,raw.values(),strict=True)}
    d=dict(totals={n:dict(success=int((a==0).sum())) for n,a in raw.items()},
           comparisons={b+'_'+a:None for a,b in combinations(names,2)})
    res=reasons(aliases,raw,d,panel)
    z=res['transfers']
    assert list(res['counts'])==names and len(z)==15
    for (i,a),(j,b) in combinations(enumerate(names),2):
        p,q=raw[aliases[i]],raw[aliases[j]]
        actual=np.asarray(z[a+'_to_'+b])
        truth=np.zeros((5,6,6),dtype=np.int64)
        for t in range(5):
            np.add.at(truth[t],(p[:,t].flatten(),q[:,t].flatten()),1)
        np.testing.assert_array_equal(truth,actual)
    raw[aliases[-1]][0,0,0]=0 if raw[aliases[-1]][0,0,0] else 5
    try:
        reasons(aliases,raw,d,panel)
    except AssertionError:
        pass
    else:
        raise AssertionError('altered source accepted')
    print('75 task matrices checked for six arms. Corrupt lane rejected.')


if __name__=='__main__':
    check()
