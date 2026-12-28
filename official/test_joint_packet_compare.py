"""Confirm the pinned parent and two-point contrast algebra against raw synthetic counts."""
import json
from pathlib import Path
import numpy as np
from joint_packet_compare import ORDER,PAIRS,INTERACTIONS,analyze
from joint_source import parse,key,device,source,ARMS
from five_banks import BANKS


def check(root):
    names=[key(84,m,a) for m in ARMS for a in (85,86)]
    assert len(set(names))==12
    for name in names:
        assert key(*parse(name))==name and [device(name,j) for j in BANKS]==[0,0,1,0,1]
    for name in ('w88dbalance85','b86deepbag86','b86dbalance87','w88formed85','b86formed84','b86plain86','b86mixed87'):
        try:
            parse(name)
        except AssertionError:
            continue
        raise AssertionError(name)
    for name in (names[0],names[6]):
        record=source(root,name)[1]
        assert record==json.loads(Path('densePoint85.json').read_bytes())['training'][name]
    rng=np.random.default_rng(403)
    slots=np.tile(np.arange(40)//2,(5,5,1))
    x=rng.integers(0,3,(*slots.shape,12))
    d=analyze(x,slots,reps=200)
    assert d['family']==21 and d['groups']==ORDER and d['seed']==980097
    assert d['slots']==500 and len(d['items'])==21
    for a,b in PAIRS:
        diff=[]
        for age in (85,86):
            v=(x[...,ORDER.index((a,age))]==0).mean()-(x[...,ORDER.index((b,age))]==0).mean()
            diff.append(100*v)
            assert abs(d['items'][f'{a}_{b}_{age}']['pp']-diff[-1])<1.e-10
        assert abs(d['items'][f'{a}_{b}_mean']['pp']-np.mean(diff))<1.e-10
    for l,h,k,j in INTERACTIONS:
        t=[]
        for age in (85,86):
            z=[(x[...,ORDER.index((m,age))]==0).astype(int) for m in (l,h,k,j)]
            t.append(100*(z[0]-z[1]-z[2]+z[3]).mean())
            assert abs(d['items'][f'{l}_{h}_{k}_{j}_{age}']['pp']-t[-1])<1.e-10
        assert abs(d['items'][f'{l}_{h}_{k}_{j}_mean']['pp']-np.mean(t))<1.e-10
    assert d['improved']==all(d['items'][k]['joint'][0]>0 for k in ('DB_D_mean','DB_DRand_mean'))
    y=np.zeros_like(x)
    assert not analyze(y,slots,100)['improved']
    y[...,ORDER.index(('P',86))]=1
    assert not analyze(y,slots,100)['improved']
    print('P85 and D85, twelve names, card order, 21 comparisons and constant cases passed')


if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]))
