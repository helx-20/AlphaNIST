"""Exercise the per-slot outcomes, cross tables and summary checks without a simulator."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import numpy as np

from grow_novel import compare
from grow_novel_note import valid_overlap,show_three,SIZE
from test_grow_novel import rejects


def group(x,bad,cut):
    slots=np.array(x)
    where=np.array(bad)
    tape=dict(slots=slots,where=where,slot=slots[where],when=np.r_[np.arange(8),20,21])
    flag=np.isin(np.arange(len(x)),cut)
    late=(tape['when']>10)&~flag
    status=((~(late|flag)).astype(int),flag,late.astype(int))
    return [tape,tape],[status,status]


def test():
    a=group([0,1,2,5,8,3,0,3,12,13],[3,4],[])
    b=group([0,1,2,3,4,5,6,7,8,9],[3,6],[])
    c=group([0,1,2,3,4,5,6,7,8,9],[1,4],[3])
    d=compare([a,b,c],np.arange(SIZE)%5,np.zeros(SIZE,bool),360)
    for kind in ('common','full'):
        common=kind=='common'
        x=d[kind]
        valid_overlap(x,common)
        assert x['exclusive']['B']['matrix'][3][1]==1
        assert x['exclusive']['C']['matrix'][3][3]==1
        assert x['exclusive']['A']['matrix'][0 if common else 2][0 if common else 2]==1
        for f in ('union','cells','exclusive','arms'):
            z=deepcopy(x)
            if f=='union':
                z['union']['total']+=1
            elif f=='cells':
                z['cells']['A']['by_task'][0]+=1
            elif f=='exclusive':
                z['exclusive']['B']['matrix'][3][1]+=1
            else:
                z['arms']['C']['displaced_only']-=1
            rejects(valid_overlap,z,common)
    fake=dict(per_10k={f:0.5 for f in ('paths','roots','slots','novel','root_ess','loss_root_ess')})
    d.update(order=list('abc'),reports={k:dict(summary=fake) for k in 'abc'},inherited=dict(total=12))
    out=StringIO()
    with redirect_stdout(out):
        show_three('growtree',d)
    result=out.getvalue()
    assert '| 相同开局数 | B | C | 0 | 1 | 0 | 1 |' in result
    assert '| 全程 | C | B | 0 | 0 | 0 | 2 |' in result
    print('dual peer directions, seven cells, draw and displacement checks passed')


if __name__=='__main__':
    test()
