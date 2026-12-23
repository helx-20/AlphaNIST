"""Check self vs cross-rotations, shared slots, round-trip projection and safety checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from familiar_data import WORKERS,row_key,folder,project
from familiar_score import compute,grid,PAIRS


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('missing validation')


def test():
    assert [row_key(x) for x in WORKERS]==[66,66,70,70,72,72]
    slots=np.tile(np.array([0,0,0,1]),(6,5,1))
    ys={k:np.zeros_like(slots) for k in grid()}
    for i,s in enumerate(PAIRS):
        m=np.repeat(np.arange(3),2)==i
        ys['long'+str(s)][m]=1
        ys['ordinary'+str(s)][~m]=1
        ys['history'+str(s)][:]=1
    result=compute(ys,slots,100)
    assert (result['own_trials'],result['other_trials'])==(120,240)
    a=result['contrasts']['long-ordinary']
    assert a['net_own']==[40]*3 and a['net_other']==[-80]*3
    assert a['by_pair_pp']==[200.]*3 and a['by_bank_pp']==[200.]*6
    assert a['gap']==dict(pp=200.,interval=[200.,200.])
    assert result['contrasts']['history-ordinary']['gap']['pp']==100.
    assert result['scores']['history']['own_counts']==[40,40,40]
    # A difficult table affects all models. Each participates equally in both columns.
    for s in PAIRS:
        ys['long'+str(s)][:]=slots
        ys['ordinary'+str(s)][:]=0
        ys['history'+str(s)][:]=0
    ys['history66'][0]=slots[0]
    r=compute(ys,slots,200)
    q=r['contrasts']['long-ordinary']
    assert q['own']['pp']==q['other']['pp']==25.
    assert q['gap']==dict(pp=0.,interval=[0.,0.])
    # Only one table and one policy change. Hand-compute ratios for whole-slot draws.
    rng=np.random.default_rng(7341)
    draws=np.zeros(200)
    for _ in range(5):
        f=rng.integers(0,2,(200,2)).sum(1)
        draws+=f/(6-2*f)
    t=r['contrasts']['history-ordinary']
    assert t['net_own']==[5,0,0] and t['net_other']==[0,0,0]
    np.testing.assert_allclose(t['gap']['interval'],np.percentile(draws*(100/30),[2.5,97.5]))
    assert t['gap']['pp']==t['own']['pp'] and t['other']['pp']==0
    ys['history72'][0,0,0]=2
    reject(lambda:compute(ys,slots,100))
    with TemporaryDirectory() as x:
        f=folder(Path(x),3650000)/'bank.pt'
        a=dict(info={'tasks':['test']},cells=torch.tensor([0]),state=torch.tensor([1.]),skip='unused')
        assert project(a,f,True)==project(a,f,False)
        assert set(torch.load(f,weights_only=True))=={'cells','state','info'}
        reject(lambda:project(dict(a,cells=a['cells'].float()),f,False))
        reject(lambda:project(dict(a,state=torch.tensor([2.])),f,True))
        reject(lambda:folder(Path(x),8741))


if __name__=='__main__':
    test()
    print('FAMILIAR_OK')
