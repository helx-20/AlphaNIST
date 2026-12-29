"""Exhaust all histories up to eight visits and all requested sample sizes."""
from itertools import combinations
import numpy as np
from force_history import chances


def test():
    rows=np.array([(n,f,c) for n in range(1,9) for f in range(n+1) for c in range(f+1)],int)
    for k in range(1,11):
        got=chances(*rows.T,k)
        want=[]
        for n,f,c in rows:
            pairs=[]
            for subset in combinations(range(n),min(n,k)):
                hit=min(subset)<c
                pairs.append([hit,hit and max(subset)>=f])
            want.append(np.mean(pairs,axis=0))
        np.testing.assert_allclose(got,want,atol=1.e-14)
    print(10*len(rows),'exact history checks passed')


if __name__=='__main__':
    test()
