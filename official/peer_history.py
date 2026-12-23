"""Describe late failures using only OTHER seeds of the same slot under the common 53k policy."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import SEEDS,STAMP,TASKS
from long_panel import indicators,read_lanes
from start_series import starting
from state_risk import digest


GROUPS=('none','all_fast','slow_no_fail','failed')
STATES=('clean_by100','clean_later','safety','timeout')


def states(y,t):
    v=indicators(y,t)
    result=np.where(v['clean'],(~v['by100']).astype(int),y+1)
    assert np.isin(result,range(4)).all()
    return result.astype(np.int64)


def peers(slots,base,width=512):
    """Only the same bank and task count. Drop all lanes in the target seed."""
    assert slots.ndim==3 and slots.shape==base.shape and slots.dtype.kind in 'iu'
    assert slots.min()>=0 and np.isin(base,range(4)).all()
    assert width>0 and slots.shape[2]%width==0
    seed=np.arange(slots.shape[2])//width
    blocks=slots.shape[2]//width
    groups=np.empty_like(base,dtype=np.int64)
    counts=np.zeros_like(groups)
    for b,t in np.ndindex(slots.shape[:2]):
        _,ix=np.unique(slots[b,t],return_inverse=True)
        def others(keep):
            n=np.bincount(ix,weights=keep)[ix]
            sk=ix*blocks+seed
            return (n-np.bincount(sk,weights=keep)[sk]).astype(np.int64)
        n=others(np.ones_like(ix))
        failed=others(base[b,t]>=2)
        slow=others(base[b,t]==1)
        assert ((n>=failed+slow)&(failed>=0)&(slow>=0)).all()
        counts[b,t]=n
        groups[b,t]=np.select([n==0,failed>0,slow>0],[0,3,2],default=1)
    assert np.array_equal(counts==0,groups==0)
    return groups,counts


def tally(m):
    assert m.shape==(4,4) and m.min()>=0
    a,b=m.sum(1),m.sum(0)
    d=b-a
    assert d.sum()==0
    return dict(n=int(m.sum()),transition=m.tolist(),clean=int(d[:2].sum()),by100=int(d[0]),
                safety=int(d[2]),timeout=int(d[3]),
                entered_timeout=int(m[:3,3].sum()),left_timeout=int(m[3,:3].sum()))


def tables(start,end,group,n):
    assert start.shape==end.shape==group.shape==n.shape
    assert all(np.isin(x,range(4)).all() for x in (start,end,group))
    assert np.array_equal(group==0,n==0) and n.min()>=0
    def tab(mask):
        v=np.bincount((4*start[mask]+end[mask]),minlength=16).reshape(4,4)
        assert v.sum()==mask.sum()
        return v
    all_cells=tab(np.ones_like(start,dtype=bool))
    strata=[tab(group==j) for j in range(4)]
    subtasks=[[tab((group==j)&(np.arange(start.shape[1])[None,:,None]==i))
               for i in range(start.shape[1])] for j in range(4)]
    assert np.array_equal(np.sum(strata,axis=0),all_cells)
    assert np.array_equal(np.sum(subtasks,axis=1),strata)
    freq={}
    for name,mask in [('one',n==1),('two',n==2),('three_or_more',n>=3)]:
        freq[name]=[tab(mask&(group==j)) for j in range(1,4)]
    assert np.array_equal(np.sum(list(freq.values()),axis=0),strata[1:])
    return dict(all=tally(all_cells),groups={k:tally(v) for k,v in zip(GROUPS,strata,strict=True)},
                by_task={k:[q.tolist() for q in vs] for k,vs in zip(GROUPS,subtasks,strict=True)},
                with_peers={k:{label:tally(q) for label,q in zip(GROUPS[1:],v,strict=True)}
                            for k,v in freq.items()})


def run(root,mode):
    early,sl,files=starting(root,with_split=False)
    p=Path('refreshFive59000.json')
    q=Path('refreshEndpoint54.json')
    x=Path('endpointOrigin54.json')
    old=json.loads(x.read_bytes())
    assert old['manifest']==STAMP and old['initial']==files
    assert old['endpoint']==digest(q) and json.loads(q.read_bytes())['evaluation']==digest(p)
    late,ids=read_lanes(root,[json.loads(p.read_bytes())])
    assert np.array_equal(sl,ids) and sl.shape==(5,5,4096)
    group,n=peers(sl,states(*early['base53']))
    before,after=early['plain54'],late['plain59']
    for key,mask in indicators(*after).items():
        assert old['counts']['plain59'][key]==int(mask.sum())
    before_counts=json.loads(Path('officialFive.json').read_bytes())['totals']['ordinary']
    assert int((before[0]==0).sum())==before_counts['success']
    panels={'plain59_minus_plain54':(before,after)}
    stamps={'initial':files,'origin':digest(x),'late':digest(p)}
    if mode=='entropy':
        from long_paired import recover
        f=Path('entropySuite60.json')
        h=Path('entropyPaired60.json')
        data=json.loads(h.read_bytes())
        assert data['evaluation']==digest(f) and data['training']==digest(Path('entropyPair5000.json'))
        native,indices=recover(root,json.loads(f.read_bytes()),'entropy')
        assert np.array_equal(indices,sl)
        assert np.array_equal(native['ordinary'],before) and np.array_equal(native['plain59'],after)
        panels.update(bonus59_minus_plain54=(before,native['bonus59']),
                      bonus59_minus_plain59=(after,native['bonus59']))
        stamps['entropy']=digest(h)
    else:
        assert mode=='ordinary'
    out={k:tables(states(*a),states(*b),group,n) for k,(a,b) in panels.items()}
    if mode=='entropy':
        for label in ('clean','by100','safety','timeout'):
            row=data['pairs']['bonus59_minus_plain59']['outcomes'][label]
            assert row['net']==out['bonus59_minus_plain59']['all'][label]
        for k in GROUPS:
            a,b,c=[item['groups'][k] for item in out.values()]
            for field in ('clean','by100','safety','timeout'):
                assert b[field]-a[field]==c[field]
    return dict(sources=stamps,manifest=STAMP,trials=sl.size,tasks=list(TASKS),seeds=list(SEEDS),
                states=list(STATES),groups=list(GROUPS),source_round=53000,excluded='whole_seed',
                peer_count=np.bincount(n.ravel()).tolist(),comparisons=out)


if __name__=='__main__':
    assert len(sys.argv)==3
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
