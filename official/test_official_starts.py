from itertools import product
import official_starts as stats


def test():
    original=stats.SIZE
    try:
        stats.SIZE=3
        live=[q for q in product(range(4),repeat=5) if sum(q)==3]
        for done in ([0,0,1,1,0],[2,3,0,1,1],[0,0,0,0,0],[17,20,18,19,30]):
            for first in [None,*live]:
                actual=[]
                for a in live if first is None else (first,):
                    for b in live:
                        draws=[n+y-x for n,x,y in zip(done,a,b)]
                        if min(draws)>=0:
                            actual.append(draws)
                lo,hi=stats.limits(done,first)
                assert lo==list(map(min,zip(*actual)))
                assert hi==list(map(max,zip(*actual)))
    finally:
        stats.SIZE=original
    assert original==8192


if __name__=='__main__':
    test()
    print('completed counts with known or unknown initial occupancies verified against enumeration')
