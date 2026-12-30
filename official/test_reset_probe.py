"""Check original per-lane actions, task and the five-condition schedule without a simulator."""
from pathlib import Path
import torch,sys
from reset_probe import order,source,scheduled,EASE,BASE,digest


def check(root,phase):
    assert EASE==digest(BASE/'ease_replay.py')
    for j,(_,sig,seed,i,src,v,h) in enumerate(source(root,phase)):
        assert len(src)==2560 and v.shape==(2560,8) and v.isfinite().all()
    assert j+1==scheduled(phase)
    combos=[tuple(order(k)) for k in range(40)]
    assert all(sorted(u)==list(range(5)) for u in combos)
    for p in zip(*combos):
        assert [p.count(k) for k in range(5)]==[8]*5
    print('First actions checked',phase,(j+1)*2560,'positions',len(combos)*5)


if __name__=='__main__':
    check(Path(sys.argv[1]),sys.argv[2])
