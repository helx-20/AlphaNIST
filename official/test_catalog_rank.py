"""Exercise shared controls, simultaneous envelopes, ties and bank omissions."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_rank import assessment
from rank_sensitivity import draw
from search_scoring import contrasts


def test():
    rng=np.random.default_rng(112)
    slots=rng.integers(0,16,size=(5,5,33))
    values=rng.integers(0,2,size=(*slots.shape,8),dtype=np.int8)
    z=values[...,1:]-values[...,:1]
    z[...,2]=z[...,1]
    labels=list('abcdefg')
    r=assessment(z,slots,labels,200)
    assert r['methods']['b']['rank']+1==r['methods']['c']['rank']
    assert r['methods']['c']['first']==0
    v=contrasts(z,slots,labels,reps=200)
    for m in labels:
        np.testing.assert_allclose(v[m]['macro']['interval'],r['methods'][m]['individual'],atol=1.e-10)
    for i in range(5):
        check=np.delete(z,i,axis=0).sum((0,1,2))
        for j,m in enumerate(labels):
            assert check[j]==r['methods'][m]['omitted'][i]
            assert int(np.argsort(-check,kind='stable')[0]==j)==(r['methods'][m]['omitted_rank'][i]==1)
    actual=draw(z,slots,200)-100*z.mean((0,1,2))
    expected=np.max([np.abs(actual[:,a]-actual[:,b]) for a,b in combinations(range(7),2)],axis=0)
    assert len(r['pairs'])==21
    np.testing.assert_allclose(np.percentile(expected,95),r['pair_radius'],atol=1.e-10)
    np.testing.assert_allclose(np.percentile(abs(actual).max(1),95),r['baseline_radius'],atol=1.e-10)
    tied=assessment(-np.ones_like(z),slots,labels,100)
    assert tied['order']==labels and tied['methods']['a']['first']==100
    assert tied['pair_radius']==0 and tied['lead']['net']==0
    z[0,0,0,:2]=[1,-1]
    try:
        assessment(z,slots,labels,200)
    except AssertionError:
        return
    raise AssertionError('accepted inconsistent control')


def historical(root):
    from global_suite import run
    _,d,slots=run(root,55000)
    names=['poolplain','pooltree','flowplain','flowtree']
    ctrl=(d['adaptive'][0]==0).astype(np.int8)
    z=np.stack([(d[m][0]==0).astype(np.int8)-ctrl for m in names],axis=-1)
    ranks=assessment(z,slots,names)
    known=contrasts(z,slots,names)
    for m,v in known.items():
        np.testing.assert_allclose(v['macro']['interval'],ranks['methods'][m]['individual'],atol=1.e-10)
    assert len(ranks['pairs'])==6


if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    if len(sys.argv)==2:
        historical(Path(sys.argv[1]))
    print('common draws, ranking, ties and two simultaneous families checked')
