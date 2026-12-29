"""Enumerate all conversions on small panels near the 102-failure target."""
from itertools import product
from hundred_gap import LIMIT,allocation

def test_gap():
    cases=0
    for a,b,c,d in product(range(6),range(6),range(6),range(LIMIT-10,LIMIT+5)):
        v=allocation(a,b,c,d)
        assert v['after_early']==max(b+c+d-LIMIT,0)
        assert v['after_mid']==max(c+d-LIMIT,0)
        assert v['gap']==max(d-LIMIT,0)
        valid=[z for x,y,z in product(range(a+1),range(b+1),range(c+1)) if a+b+c+d-x-y-z<=LIMIT]
        assert v['late_need']==min(valid,default=None)
        cases+=1
    print(cases,'allocations verified')


if __name__=='__main__':
    test_gap()
