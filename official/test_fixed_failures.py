"""Check complete starts, half-credit, tail exclusions and pooled two-period estimates."""
from fractions import Fraction as Q
from pathlib import Path
from fixed_failures import Counts,describe,read,render


def check():
    a=Counts(20,7,0,0)
    b=Counts(16,9,2,3)
    x=describe((a,[a],[22,8,8,0]),(b,[b],[18,8,11,3]))
    assert x['loss']==Q(7,5) and x['new']==Q(3,2) and x['gained']==0
    assert x['double']==x['paths']==2 and x['tail']==[0,0,1,1] and x['mix']==0
    assert x['per_10k']==Q(15000,16)
    groups=read(Path(__file__).parent)
    fixed=groups['固定'][-1]
    dynamic=groups['动态'][-1]
    assert fixed['missing']==1501968 and fixed['loss']==Q(1501968*671969,36741330)
    assert fixed['new']==Q(60059,2) and fixed['gained']==12555 and fixed['paths']==29815
    assert fixed['paths']+fixed['tail'][2]==29824 and fixed['gained']+fixed['tail'][1]==12544
    assert dynamic['missing']==1817908 and dynamic['new']==25791 and dynamic['gained']==-25531
    assert dynamic['paths']==-18304
    for x in (dynamic,fixed):
        assert sum(v[2] for v in x['by_task'])==x['gained']
        assert sum(v[3] for v in x['by_task'])==x['paths']
    t='\n'.join(render(groups))
    assert t.count('RJ45')==2 and '51.0%' in t and '109.3%' in t
    print('Checked both complete cohorts and censored late starts')


if __name__=='__main__':
    check()
