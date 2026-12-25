"""Reject stale review, table and eligibility snapshots. On host H, verify the real sampler."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
import torch
from cut_draw import accept,install,stamp,OLD,NEW,SLOT,FIT,REVIEW,GATE,evidence
from test_proposal_draw import reject,BANK


def change(obj,path,value):
    obj=deepcopy(obj)
    p=obj
    for name in path[:-1]:
        p=p[name]
    p[path[-1]]=value
    return obj


def test(root):
    fit=evidence(root/'slotFit80.json',FIT)
    review=evidence(root/'slotReview80.json',REVIEW)
    accept(fit,review)
    for k,v in [('slots',0),('examples',12),('inputs',OLD),('file',OLD),
                ('law.source',NEW),('law.deciles',OLD),('law.combination',.5),
                ('law.sha',OLD),('law.grid',[]),('law.cost',[1.,2.,3.,4.,5.])]:
        reject(accept,change(fit,k.split('.'),v),review)
    for k,v in [('stats.family',6),('stats.valid',False),('stats.same',True),
                ('stats.improved',False),('source',SLOT),('q',NEW),('fit',GATE),
                ('stats.rows.review.deciles.raw.joint',[-.01,.002]),
                ('stats.rows.holdout.deciles.adam.value',.5),
                ('stats.rows.holdout.deciles.raw.sd',float('nan'))]:
        reject(accept,fit,change(review,k.split('.'),v))
    print('two inference families, table provenance and independent data guards passed')


def real(root,work):
    from pool_catalog import check
    from flow_draw import Evolving
    from grow_source import parent_risk
    from more_plan import REFERENCE,START,TABLE
    torch.set_num_threads(2)
    risk=parent_risk(root,'growplain',REFERENCE)['scores']
    cells=check(root,BANK)['cells']
    law=Evolving(cells,77,risk)
    law.draw(4096)
    src=work/'moment76both.json'
    ref=evidence(src,GATE)['data']['review']['sha']
    reject(install,law,src,FIT,START,TABLE,ref)
    reject(install,law,src,GATE,START,TABLE,NEW)
    assert stamp(law.q.numpy())==OLD
    state=law.generator.get_state().clone()
    receipt=install(law,src,GATE,START,TABLE,ref)
    assert receipt['discarded']==65536-4096 and receipt['new']==SLOT
    assert torch.equal(state,law.generator.get_state())
    q=law.q.numpy()
    np.testing.assert_array_equal(law.ratio.numpy(),(law.p.numpy()/q).astype(np.float32))
    drawn=torch.cat([law.draw(4096) for _ in range(18)]).numpy()
    tape=torch.cat(law.tape[1:])[:len(drawn)].numpy()
    np.testing.assert_array_equal(np.searchsorted(q.cumsum(),tape,'right'),drawn)
    np.testing.assert_allclose(np.bincount((cells%5).numpy(),weights=law.ratio.numpy()*q),.2,atol=1.e-8)
    reject(install,law,src,GATE,START,TABLE,ref)
    print('cold install, 262144 ratios, 73728 fresh choices and no accidental reinstall passed')


if __name__=='__main__':
    test(Path(sys.argv[1]))
    if len(sys.argv)>2:
        real(Path(sys.argv[2]),Path(sys.argv[1]))
