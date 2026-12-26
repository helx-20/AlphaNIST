"""Synthetic checks only. Never persist test scores under an evaluation filename."""
import sys
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
from copy import deepcopy
import action_note as n
import action_effects as eff
import numpy as np


def example():
    rng=np.random.default_rng(912)
    # Arbitrary counts respecting 5 x 20,480 tests per checkpoint.
    a=rng.integers(115,300,size=(5,48))
    b=rng.integers(5,46,size=(5,48))
    c=np.stack([20480-a-b,a,b])
    rates=c[0].sum(0)/1024.
    x=eff.contrast(rates)
    y=eff.contrast(rates+rng.normal(0,.033,(5000,48)))
    info=eff.intervals(x,y,eff.NAMES)
    info.update(decisions=eff.decide(info['items']),order=eff.ORDER,outcomes=eff.RESULTS,
                seed=8541,draws=5000,strata=25,counts=c.tolist())
    return info


def test():
    stats=example()
    root=Path(__file__).parent
    book=n.summarize([n.ledger(root,74,36)])
    s=StringIO()
    with redirect_stdout(s):
        n.render(stats,book)
    rows=s.getvalue().splitlines()
    width=0
    for r in rows:
        if r.startswith('|'):
            width=width or r.count('|')
            assert r.count('|')==width,r
        else:
            width=0
    assert sum(1 for r in rows if r.startswith('| [7') or r.startswith('| [80]'))==8
    for path,val in [(('draws',),3000),(('seed',),1),(('critical',),1.),(('counts',0,2,17),20480),
                     (('items','D_A_mean','joint'),None),(('items','D_B_77','direction'),'bad'),
                     (('items','interaction_shift','pp'),.12345),(('items','D_plain_slope','se'),-1.),
                     (('decisions','D_plain','average'),None)]:
        q=deepcopy(stats)
        r=q
        for k in path[:-1]:
            r=r[k]
        r[path[-1]]=val
        try:
            n.check(q)
        except (AssertionError,TypeError):
            pass
        else:
            raise AssertionError(path)
    print('Synthetic counts, independent trend calculations, interval checks, table structure and 9 rejections passed')


if __name__=='__main__':
    test()
