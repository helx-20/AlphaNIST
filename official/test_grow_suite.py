"""Keep both 59k trajectories distinct and bind both sources to their own original policy."""
from pathlib import Path
import sys
import torch

from grow_suite import anchors,matched,reconcile,label,old,job,METHODS,AGES,schedule


def test():
    keys=[label(m,t) for t in AGES for m in METHODS]
    assert len(keys)==len(set(keys))==14
    assert not set(keys)&{old(m,k) for k in (58,59) for m in METHODS}
    for t in AGES:
        pairs=schedule(t)
        assert len(set(pairs))==len(pairs)==(7 if t==65000 else 5)
        assert pairs[0]==tuple(label(m,t) for m in METHODS)
        assert all((old(m,59),label(m,t)) in pairs for m in METHODS)
    for bad in ('flowplain59','growtree58','growplain66','growtree059','histtree59'):
        try:
            job(None,'original',bad,8741)
        except AssertionError:
            continue
        raise AssertionError('unsupported eval alias')


if __name__=='__main__':
    test()
    if len(sys.argv)==2:
        torch.set_num_threads(2)
        root=Path(sys.argv[1])
        r,data,slots=matched(root,anchors(root),59000)
        for k in (58,59):
            print(k,reconcile(r,k,[old(m,k) for m in METHODS]))
        assert [int((data[m][0]==0).sum()) for m in r['order']]==[100921,100910,101579,101452]
    print('extension evaluation anchors passed')
