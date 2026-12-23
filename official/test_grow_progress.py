"""Exercise reporting with pre-existing records only. Test charts are never result charts."""
from copy import deepcopy
from pathlib import Path
import sys

from grow_progress import records,paired,unfold,ARMS
from grow_curve import draw


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise RuntimeError('an inconsistent record was accepted')


def example(last):
    assert last in (59,65)
    old={t:d for t,_,d in records(Path(__file__).parent,59)}
    for age,d in old.items():
        one=deepcopy(d)
        one['counts']={m:one['counts'][m[:-2]] for m in one['order']}
        p=one['pairs']['flowtree_minus_flowplain']
        one['pairs']={'pair':p}
        for key in ('reference','candidate'):
            p[key]+=str(age)
        paired(one)
        p['outcomes']['safety']['by_bank'][0]+=1
        reject(lambda:paired(one))
        p['outcomes']['safety']['by_bank'][0]-=1
        p['slots']['total']-=1
        reject(lambda:paired(one))
        p['slots']['total']+=1
        one['counts']['flowtree'+str(age)]['clean']-=1
        reject(lambda:paired(one))
    # Only for testing geometry. Reuse real, earlier scores and intervals under a visible test label.
    new={}
    for age in range(59,last+1):
        d=old[55+(age-59)%4 if age<65 else 59]
        new[age]=dict(counts={f'grow{s}{age}':d['counts']['flow'+s] for s in ARMS},
                      pairs={f'growtree{age}_minus_growplain{age}':d['pairs']['flowtree_minus_flowplain']})
    data,split,early=unfold(old,new)
    assert sorted(data)==list(range(54,last+1))
    assert early['plain']['clean']==101579 and early['tree']['clean']==101452
    assert split[58]['net']==-11
    return data,split,early


if __name__=='__main__':
    if len(sys.argv)==3:
        draw(*example(int(sys.argv[1])),Path(sys.argv[2]),preview=True)
    else:
        example(59)
        example(65)
        print('GROW_PROGRESS_OK')
