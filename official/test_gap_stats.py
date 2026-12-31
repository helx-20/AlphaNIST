import itertools
import numpy as np
from gap_stats import CELLS,stats


def main():
    # All 256 binary patterns for the two process repeats in four settings.
    bits=np.array(list(itertools.product([0,1],repeat=8))).reshape(256,4,2)
    for i,v in enumerate(bits):
        z={k:np.broadcast_to(a[:,None,None,None]*51.,(2,1,10,8)) for k,a in zip(CELLS,v,strict=True)}
        d=stats(z)
        a,b,c,e=4*v.sum(1)
        assert d['change']==dict(shorten=(b+e-a-c)/2,faster=(c+e-a-b)/2,interaction=e-c-b+a,net=e-a)
        for name,r in d['comparisons'].items():
            x,y=(v[CELLS.index(k)] for k in name)
            assert r['off']==2*x.sum()*(2-y.sum()) and r['on']==2*y.sum()*(2-x.sum())
            assert r['flip']==r['off']+r['on']
        assert d['commands']['net']['lower']==int(e<a)
    print('crossed two-process comparisons',i+1)


if __name__=='__main__':
    main()
