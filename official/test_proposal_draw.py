"""Validate cold installation on a real Evolving sampler and reject mixed gate evidence."""
from copy import deepcopy
import sys,json
from pathlib import Path
import numpy as np
import torch
from flow_draw import Evolving
from pool_catalog import check,score_table
from proposal_draw import OLD,NEW,FIRST,eligible,evidence,change,locked,stamp

BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'


def reject(fn,*a):
    try:
        fn(*a)
    except AssertionError:
        return
    raise RuntimeError('invalid input passed')


def simple():
    n=100
    a=Evolving(torch.arange(n)%5,13,torch.linspace(.001,.95,n,dtype=torch.double))
    u=a.draw(27)
    assert len(a.buffer)==65536-27 and len(u)==27
    x=np.linspace(.6,1.4,n)/n
    reject(change,a,x*.9)
    remain=change(a,x)
    assert remain==65536-27 and len(a.buffer)==0 and a.at==a.order==[]
    assert torch.equal(a.q,a.tables[0]) and torch.equal(a.ratio[None],a.ratios)
    i=a.draw(100)
    np.testing.assert_array_equal(i.numpy(),np.searchsorted(x.cumsum(),a.tape[1][:100].numpy(),side='right'))
    np.testing.assert_allclose(a.mass(i,None).numpy(),1/n/x[i.numpy()],rtol=1.e-7)
    a.at.append(1)
    reject(change,a,x)
    print('sampler tape, reset law, target weights and stale history checks passed')


def local(root,path):
    from grow_source import parent_risk
    from more_plan import REFERENCE
    first=evidence(path,FIRST)
    # These in-memory objects exercise only the eligibility guard, never the launch path.
    tmp=deepcopy(first)
    tmp['mode']='both'
    tmp['start_digests']=1728
    tmp['data']['holdout']=deepcopy(tmp['data']['review'])
    tmp['data']['holdout']['sha']='a'*64
    reject(eligible,first,tmp)
    tmp['candidate']=True
    rows=eligible(first,tmp)
    z=tmp['data']['holdout']['comparison']['differences']['fitted_minus_current']['raw']
    z['joint'][1]=1.
    reject(eligible,first,tmp)
    cells=check(root,BANK)['cells']
    risk=parent_risk(root,'growplain',REFERENCE)['scores']
    p,q=score_table(cells,risk)
    direct=Evolving(cells,771,risk)
    direct.draw(4096)
    u=locked(q.numpy(),rows)
    assert stamp(q.numpy())==OLD and stamp(u)==NEW
    reject(locked,q.numpy()[::-1].copy(),rows)
    bad=deepcopy(rows)
    bad[1]['new']+=.0001
    bad[2]['new']-=.0001
    reject(locked,q.numpy(),bad)
    assert change(direct,u)==65536-4096
    assert torch.equal(direct.p,p)
    stats=np.bincount((cells%5).numpy(),weights=u*direct.ratio.numpy())
    np.testing.assert_allclose(stats,.2,atol=1.e-8)
    draws=torch.cat([direct.draw(4096) for _ in range(17)]).numpy()
    tape=torch.cat(direct.tape[1:])[:len(draws)].numpy()
    np.testing.assert_array_equal(draws,np.searchsorted(u.cumsum(),tape,side='right'))
    print(len(draws),'real draws, all slots, two tape refills and version guard checked')


if __name__=='__main__':
    torch.set_num_threads(2)
    simple()
    if len(sys.argv)>1:
        local(*map(Path,sys.argv[1:]))
