"""Check the matched noise windows, signs, earlier four intervals and 25 strata."""
import copy
import numpy as np
from slot_probe_stats import (curves,seven,recover,ORDER,BRIDGE,PRIMARY,PRIOR,intervals,
                              TABLES,GROUPS,LEVELS,ARMS,AGES,draw_by_task)
import probe_stats as old


def must_fail(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted a swapped or altered result')


def manual(z):
    rows={}
    for g in GROUPS:
        x=z.mean(-2) if g=='overall' else z[...,4,:]
        for tab in TABLES:
            for lvl in LEVELS[:2]:
                v=[]
                for a in AGES:
                    p,s=(ORDER.index((tab,lvl,m,a)) for m in ARMS)
                    v.append(x[...,s]-x[...,p])
                rows[tab+'_'+g+'_'+lvl]=np.stack(v,axis=-1)
            k=tab+'_'+g+'_'
            rows[k+'interaction']=rows[k+'scaled']-rows[k+'native']
        rows['change_'+g]=rows['fixed_'+g+'_interaction']-rows['dynamic_'+g+'_interaction']
    y=curves(z)
    assert len(y)==len(rows)==14 and set(y)==set(rows)
    for k in y:
        np.testing.assert_allclose(y[k],rows[k],atol=1e-12)
        np.testing.assert_allclose(seven(y)[k],sum(rows[k][...,i]/7. for i in range(7)),atol=1e-12)


def test():
    rng=np.random.default_rng(56780)
    manual(rng.normal(size=(5,64)))
    manual(rng.normal(size=(210,5,64)))
    z=np.zeros((5,64))
    z[4,ORDER.index(('fixed','scaled','split',79))]=7
    z[4,ORDER.index(('fixed','scaled','split',80))]=-7
    assert seven(curves(z))['change_rj45']==1
    assert np.isclose(seven(curves(z))['fixed_overall_scaled'],.2)
    assert curves(z)['change_rj45'].mean()==0.
    # The same per-bank cells, with deliberately unequal multiplicities across banks.
    raw=rng.integers(2,size=(5,5,53,64),dtype=np.int8)
    slots=rng.integers(0,17,size=raw.shape[:-1])
    slots[2,4,:35]=0
    prev=np.stack([raw[...,ORDER.index(('dynamic',lvl,'split' if m=='sprint' else 'plain',a))]
                   for lvl,m,a in old.ORDER],-1)
    def evaluate(v):
        return v.mean((0,2))*100,draw_by_task(v,slots,300).transpose(1,0,2)
    p,r=map(old.contrast,evaluate(prev))
    x,y=(seven(curves(u)) for u in evaluate(raw))
    control=intervals(p,r,old.PRIMARY)
    current=intervals(x,y,PRIOR)
    recover(current,control)
    altered=copy.deepcopy(current)
    altered['items'][PRIOR[0]]['joint'][0]+=.001
    must_fail(lambda:recover(altered,control))
    assert intervals(x,y,PRIMARY)['family']==4 and intervals(x,y,BRIDGE)['family']==2
    assert set(BRIDGE).isdisjoint(PRIMARY)
    zero={k:0. for k in BRIDGE}
    freeze=intervals(zero,{k:np.zeros(300) for k in BRIDGE},BRIDGE)
    assert all(v['direction']=='undefined' and v['joint'] is None for v in freeze['items'].values())
    print('25 strata, matched four, two changes, zero variance and endpoint exclusion passed')


if __name__=='__main__':
    test()
