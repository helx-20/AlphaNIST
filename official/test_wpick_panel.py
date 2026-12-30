"""Confirm the pinned parent and two-point contrast algebra against raw synthetic counts."""
import json
from pathlib import Path
import numpy as np
from wpick_compare import ORDER,PAIRS,analyze
from wpick_source import parse,key,device,source
from five_banks import BANKS


def check(root):
    names=[key(84,m,a) for m in ('plain','wpick','mixed') for a in (85,86)]
    assert len(set(names))==6
    for name in names:
        assert key(*parse(name))==name and [device(name,j) for j in BANKS]==[0,0,1,0,1]
    for name in ('w88wpick85','b86wpick84','b86plain86','b86mixed87','b86formed85','w88wpick86'):
        try:
            parse(name)
        except AssertionError:
            continue
        raise AssertionError(name)
    record=source(root,names[0])[1]
    assert record==json.loads(Path('densePoint85.json').read_bytes())['training'][names[0]]
    for k in names[:2]+names[-2:]:
        match=json.loads(Path('packetPoint'+k[-2:]+'.json').read_bytes())
        assert source(root,k)[1]==match['training'][k]
    assert ORDER==tuple((m,a) for m in ('P','W','R') for a in (85,86))
    rng=np.random.default_rng(403)
    slots=np.tile(np.arange(40)//2,(5,5,1))
    x=rng.integers(0,3,(*slots.shape,6))
    d=analyze(x,slots,reps=200)
    assert d['family']==9 and d['groups']==ORDER and d['seed']==118860
    assert d['slots']==500 and len(d['items'])==9
    for a,b in PAIRS:
        diff=[]
        for age in (85,86):
            v=(x[...,ORDER.index((a,age))]==0).mean()-(x[...,ORDER.index((b,age))]==0).mean()
            diff.append(100*v)
            assert abs(d['items'][f'{a}_{b}_{age}']['pp']-diff[-1])<1.e-10
        assert abs(d['items'][f'{a}_{b}_mean']['pp']-np.mean(diff))<1.e-10
    assert d['success_gate']==all(d['items'][y]['joint'][0]>0 for y in ('W_P_mean','W_R_mean'))
    for good in (False,True):
        y=x.copy()
        y[...,2:4]=np.where(rng.random(y[...,2:4].shape)<(.95 if good else .1),0,1)
        assert bool(analyze(y,slots,reps=200)['success_gate'])==good
    print('Four retained controls, six names, card order, gate and nine intervals passed')


if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]))
