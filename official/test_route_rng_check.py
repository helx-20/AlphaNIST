"""The repeated check must leave the recorded selector inputs untouched."""
from pathlib import Path
import numpy as np
from route_rng_check import KEY,SEED,original,check_path,same_state


def test():
    root=Path('scratch')
    for mode,level in [('step',1.),('start',.05)]:
        x=original(root,KEY,mode,level,SEED)
        y=check_path(root,KEY,mode,level,SEED)
        assert x!=y and x.relative_to(root/'route64')==y.relative_to(root/'route64repeat')
    a=np.zeros((375,2,16),dtype=np.uint8)
    b=a.copy()
    v=same_state(a,b)
    assert v['equal']==375 and v['first_different'] is None
    b[61,0,4]=1
    try:
        same_state(a,b)
    except AssertionError:
        pass
    else:
        raise AssertionError('unequal consumption accepted')
    b[61,1,4]=1
    b[100:,:,0]=8
    v=same_state(a,b)
    assert v['equal']==99 and v['first_different']==62
    print('PASS isolated RNG repeat')


if __name__=='__main__':
    test()
