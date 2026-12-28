"""Exact accounting for one-quarter inclusion, conditional on the realized candidate pools."""
import random
from fractions import Fraction as F
from pathlib import Path
import sys
from packet_counts import terms,totals,verify


def sample(rng):
    c=rng.randrange(1,10000)
    f=rng.randrange(c+1)
    return c,f,rng.randrange(f+1),rng.randrange(f+1)


if __name__=='__main__':
    rng=random.Random(119155)
    assert terms((8,8,0,2),(4,4,4,1))[4:]==[1,0,0,-1,2]
    assert terms((8,8,0,0),(8,0,0,0))[3:7]==[2,0,2,-2]
    for _ in range(1000):
        a,b=sample(rng),sample(rng)
        v,w=terms(a,b),terms(b,a)
        assert v[2:]==[-q for q in w[2:]]
        assert v[6]==(a[-1]-F(a[1],4))-(b[-1]-F(b[1],4))
        assert v[4]+v[5]==F(a[1]-b[1],4)
    for t in [(0,0,0,0),(1,2,1,1),(3,1,2,0),(8,4,2,5),(8,4,-1,1)]:
        try:
            terms(t,sample(rng))
        except AssertionError:
            continue
        raise AssertionError('malformed counts')
    if len(sys.argv)>1:
        for kind in ['base','heavy']:
            a,b=verify(Path(sys.argv[1]),kind,36)
            print(kind,totals(a,b)[-1][0:4])
    print('1000 symmetric volume and failure-rate splits checked')
