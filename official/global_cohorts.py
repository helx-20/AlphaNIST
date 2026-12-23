"""Measure the diversity and weight of failed paths across a full run. No change to training."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import OFFICIAL
from fixed_five import TASKS
from global_sources import count
from pool_catalog import SEEDS,WIDTH,SIZE
from pool_evidence import inputs
from pool_publish import BANK,REFERENCE
from state_risk import digest,load

ARMS=('poolplain','pooltree','flowplain','flowtree','histplain','histtree','histlight','flatplain')


def inspect(root,tag,arm,seed,source,p,q,ticks,flat):
    folder=root/'target20'/'search'/tag
    original=folder/f'{arm}-{seed}.pt'
    proof=folder/f'coverage-{arm}-{seed}.pt'
    assert digest(original)==source['record'] and digest(proof)==source['coverage']
    rec,bill=load(original),load(proof)
    assert rec['bank']==BANK and rec['seed']==source['seed']==seed
    assert rec['ticks']==bill['ticks']==ticks and rec['mode']==arm and bill['loss'] is True
    assert bill['fields']==['index','root','slot','safety','weight','normalized_weight','draw_multiplicity']
    draws=rec['draw_summary']
    r=draws['resets'].numpy()
    assert r.shape==(source['total_draws'],2)
    at,ix=r.astype(np.int64).T
    assert (np.diff(at//WIDTH)>=0).all() and np.array_equal(np.sort(at[:WIDTH]),np.arange(WIDTH))
    assert at.max()<(ticks+1)*WIDTH
    edges=draws.get('after',[])
    tables=draws['versions'].numpy() if 'versions' in draws else q[None]
    assert tables.shape==(1+len(edges),SIZE)
    assert np.array_equal(tables[0],np.full(SIZE,1./SIZE) if flat else q)
    np.testing.assert_allclose(tables.sum(1),1.,rtol=0,atol=1.e-10)
    assert (tables>=.5/SIZE).all()
    rows=bill['rows'].numpy()
    assert rows.shape==(source['raw_failures'],7) and np.isfinite(rows).all()
    end,who,slot,safe=rows[:,:4].astype(np.int64).T
    assert np.array_equal(rows[:,:4],np.stack([end,who,slot,safe],1)) and np.isin(safe,[0,1]).all()
    assert (np.diff(end)>0).all() and end.max()<ticks*WIDTH and who.min()>=0
    delay=end//WIDTH-who//WIDTH
    assert delay.min()>=0 and delay.max()<=349 and np.all(delay[safe==0]==349)
    order=at.argsort()
    pos=order[np.searchsorted(at[order],who)]
    assert np.array_equal(at[pos],who) and np.array_equal(ix[pos],slot)
    assert len(np.unique(who))==source['unique_failed_starts']
    version=np.searchsorted(edges,who//WIDTH,side='left')
    base=(p[slot]/tables[version,slot]).astype(np.float32)
    ratios=np.array([.25,.5,1.,4/3] if arm=='tree' else [1.],np.float32)
    ok=base[:,None]*ratios[None,:]==rows[:,4,None]
    assert (ok.sum(1)==1).all()
    _,inv,n=np.unique(who,return_inverse=True,return_counts=True)
    assert n.max()<=(4 if arm=='tree' else 1)
    assert np.bincount(inv,weights=ratios[ok.argmax(1)]).max()<=4/3+1.e-7
    assert (rows[:,5]>0).all() and np.max(np.abs(rows[:,5]-rows[:,6]))<1+1.e-10
    # Multiplicity in column 6 describes a shadow draw. Full-loss PPO used all rows, with column 5.
    return dict(slots=ix,where=pos,slot=slot,safety=safe,weight=rows[:,4],
                normalized=rows[:,5].astype(np.float32).astype(np.float64),
                birth=who//WIDTH,terminal=end//WIDTH,when=at//WIDTH,at=at,finish=end)


def complete(rows,tasks,begin,end):
    assert 0<=begin<=end-350
    sub=[]
    for a in rows:
        lo,hi=np.searchsorted(a['when'],[begin,end-349])
        keep=(a['where']>=lo)&(a['where']<hi)
        assert np.array_equal(keep,(a['birth']>=begin)&(a['birth']<=end-350))
        assert (a['terminal'][keep]<end).all()
        sub.append(dict(slots=a['slots'][lo:hi],where=a['where'][keep]-lo,
                        slot=a['slot'][keep],safety=a['safety'][keep],weight=a['weight'][keep]))
    data=count(sub,tasks,[len(a['slots']) for a in sub])
    return dict(first_birth=begin,last_birth=end-350,**data)


def period(rows,tasks,begin,end):
    assert begin<end
    snips=[]
    for a in rows:
        keep=(a['terminal']>=begin)&(a['terminal']<end)
        snips.append(dict(slots=a['slots'],**{k:a[k][keep] for k in ('where','slot','safety','weight','normalized')}))
    n=[len(r['slots']) for r in snips]
    rec=count(snips,tasks,n)
    rec.pop('starts')
    for r in snips:
        r['weight']=r['normalized']
    adjusted=count(snips,tasks,n)
    assert rec['roots']==adjusted['roots'] and rec['paths']==adjusted['paths']
    for k in ('path_ess','root_ess','mass'):
        rec['loss_'+k]=adjusted[k]
    scale=10000./((end-begin)*WIDTH*2)
    rec['per_10k']={k:scale*rec[k] for k in ('paths','roots','slots','path_ess','root_ess','loss_root_ess')}
    return dict(first_terminal=begin,last_terminal=end-1,**rec)


def run(root,name,n):
    assert n in (36,5000) and name in ARMS
    tag=f'Search{name.capitalize()}S66U{n}'
    f=Path(tag+'.json')
    data=json.loads(f.read_bytes())
    assert data['stem']==tag and data['start']==OFFICIAL and data['updates']==n
    assert not data['solver_faults'] and data['log']==digest(Path(tag+'.log'))
    assert data['arm']==('tree' if name.endswith(('tree','light')) else 'control')
    assert data['reference']['sha']==REFERENCE
    tasks,_,p,q=inputs(root)
    ticks=n*32
    rows=[inspect(root,tag,data['arm'],s,v,p,q,ticks,name=='flatplain')
          for s,v in zip(SEEDS,data['ranks'],strict=True)]
    full=period(rows,tasks,0,ticks)
    total=data['total']
    assert full['paths']==total['failed'] and full['roots']==total['unique_failed_starts']
    assert full['safety']==total['safety'] and full['timeout']==total['timeout']
    assert np.array_equal(np.array(total['by_task'])[:,2],full['by_path'])
    np.testing.assert_allclose(np.array(total['weighted_by_task'])[:,2].sum(),full['mass'],rtol=1.e-10)
    full['starts']=sum(len(r['slots']) for r in rows)
    assert full['starts']==total['completed']+2*WIDTH
    edges=[0,ticks] if n==36 else list(range(0,ticks+1,32000))
    windows=[]
    for lo,hi in zip(edges[:-1],edges[1:],strict=True):
        windows.append(dict(terminal=period(rows,tasks,lo,hi),
                            resolved=complete(rows,tasks,lo+int(lo>0),hi)))
    for k in ('paths','safety','timeout'):
        assert sum(r['terminal'][k] for r in windows)==full[k]
    # A family may terminate on either side of a window boundary.
    assert sum(r['terminal']['roots'] for r in windows)>=full['roots']
    return dict(method=name,steps=ticks*2*WIDTH,source=digest(f),tasks=list(TASKS),
                full=full,resolved=complete(rows,tasks,0,ticks),windows=windows)


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),allow_nan=False,indent=2))
