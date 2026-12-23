"""Ties, mirrored contrasts, omitted methods and common-law checks."""
from itertools import combinations
from pathlib import Path
from catalog_yield import agreement,actual,tally,METHODS,SPLIT

def test():
    p=list(combinations('abcd',2))
    x=dict(a=1,b=1,c=2,d=3)
    y=dict(a=4,b=4,c=2,d=5)
    assert agreement(p,x,y)==(3,2,1)
    assert agreement([(b,a) for a,b in p],x,y)==(3,2,1)
    assert agreement(p,x,dict(a=0,b=0,c=0,d=0))==(0,0,6)
    try:
        agreement(p,dict(x,a=float('nan')),y)
    except AssertionError:
        pass
    else:
        raise AssertionError()
    rows=actual(Path(__file__).parent)
    assert len(rows)==len(METHODS)==8 and len(SPLIT)==4
    z={m:i for i,m in enumerate(METHODS)}
    a=tally(rows,z)
    assert a[-1][0][2]==a[-1][2][2]==1
    assert a[-1][1][2]==0
    r=tally(rows,{m:v[2] for m,v in rows.items()})
    assert r[2]==[(28,0,0),(6,0,0),(4,0,0)]
    try:
        tally(rows,{k:v for k,v in z.items() if k!='histlight'})
    except KeyError:
        pass
    else:
        raise AssertionError()

if __name__=='__main__':
    test()
    print('catalog yield OK')
