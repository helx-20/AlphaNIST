"""Confirm the pinned parent and two-point contrast algebra against raw synthetic counts."""
import json
from pathlib import Path
import numpy as np
from packet_compare import ORDER,PAIRS,analyze
from packet_source import parse,key,device,source
from five_banks import BANKS


def check(root):
    names=[key(84,m,a) for m in ('plain','formed','mixed') for a in (85,86)]
    assert len(set(names))==6
    for name in names:
        assert key(*parse(name))==name and [device(name,j) for j in BANKS]==[0,0,1,0,1]
    for name in ('w88formed85','b86formed84','b86plain86','b86mixed87'):
        try:
            parse(name)
        except AssertionError:
            continue
        raise AssertionError(name)
    record=source(root,names[0])[1]
    assert record==json.loads(Path('densePoint85.json').read_bytes())['training'][names[0]]
    rng=np.random.default_rng(403)
    slots=np.tile(np.arange(40)//2,(5,5,1))
    x=rng.integers(0,3,(*slots.shape,6))
    d=analyze(x,slots,reps=200)
    assert d['family']==9 and d['groups']==ORDER and d['seed']==974806
    assert d['slots']==500 and len(d['items'])==9
    for a,b in PAIRS:
        diff=[]
        for age in (85,86):
            v=(x[...,ORDER.index((a,age))]==0).mean()-(x[...,ORDER.index((b,age))]==0).mean()
            diff.append(100*v)
            assert abs(d['items'][f'{a}_{b}_{age}']['pp']-diff[-1])<1.e-10
        assert abs(d['items'][f'{a}_{b}_mean']['pp']-np.mean(diff))<1.e-10
    print('P85, six names, card order and nine contrasts passed')


if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]))
