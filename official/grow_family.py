"""Audit weighted terminal failures by physical reset and by surviving split sibling.

This is a read-only replay. A reset denotes one actual draw on one rank,
even when other draws on that rank have the same tick or initial slot.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from grow_future import audit
from grow_novel import rows_for,outcomes
from pool_evidence import inputs
from state_risk import digest,load

NAMES=('growplain','growtree')
UNITS=(3,6,12,16)
KINDS=('single','survivor','all_failed','mixed','unresolved')
WINDOWS=('on','switch_edge','off','end_edge')


def buckets(birth,cut,stop):
    assert cut>=350 and stop-cut>=350 and (birth>=0).all() and (birth<=stop).all()
    return np.searchsorted([cut-349,cut,stop-349],birth,side='right')


def factors(base,weight):
    assert weight.ndim==1 and weight.shape==base.shape and np.all(base>0)
    exact=base.astype(np.float32)[:,None]*(np.array(UNITS)/12).astype(np.float32)[None,:]
    match=exact==weight[:,None]
    assert np.all(match.sum(1)==1)
    return match.argmax(1)


def classify(row,ends,unit,tasks,cut,stop):
    natural,erased,pending=ends
    at=row['when']
    assert natural.shape==erased.shape==pending.shape==at.shape==row['slots'].shape
    assert np.all((natural>=0)&(pending>=0)) and erased.dtype==np.bool_
    assert not np.any((natural+pending)[erased])
    leaves=natural+pending
    assert np.all((leaves+erased>=1)&(leaves<=4))
    assert not np.any(pending[at<=stop-350])
    root,first,inv,count=np.unique(row['where'],return_inverse=True,return_index=True,return_counts=True)
    assert np.all((root>=0)&(root<len(at))) and (natural[root]>=count).all()
    birth=at[root]
    slot=row['slots'][root]
    assert np.array_equal(slot[inv],row['slot']) and np.array_equal(birth[inv],row['birth'])
    assert np.array_equal(row['slot'][first],slot)
    assert unit.shape==row['where'].shape and np.isin(unit,range(4)).all()
    mass=np.bincount(inv,weights=np.asarray(UNITS)[unit])
    fork=leaves[root]>1
    assert np.array_equal(fork[inv],unit<2)
    closed=pending[root]==0
    all_failed=fork&closed&(natural[root]==count)
    mixed=fork&closed&(natural[root]>count)
    assert np.all(closed[~fork]) and np.all(count[~fork]==1)
    # Verify the physical replay against the branch weights independently.
    assert np.array_equal(all_failed,fork&(mass==12))
    assert np.isin(mass[fork&~all_failed],[3,6,9]).all()
    kind=np.select([~fork&(mass==12),~fork&(mass==16),all_failed,mixed,fork&~closed],range(5),default=-1)
    assert (kind>=0).all()
    w=row['normalized']
    assert w.shape==unit.shape and np.isfinite(w).all() and np.all(w>0)
    win=buckets(birth,cut,stop)
    assert (row['terminal'][win[inv]==0]<cut).all()
    assert (row['terminal'][win[inv]==2]<stop).all()
    task=tasks[slot]
    return dict(window=win,task=task,kind=kind,paths=count,extra=np.maximum(count-1,0),
                natural=natural[root],success=natural[root]-count,pending=pending[root],
                loss=np.bincount(inv,weights=w),mass=np.bincount(inv,weights=row['weight']),
                safety=np.bincount(inv,weights=row['safety']).astype(np.int64),inverse=inv)


def accumulate(keys,shape,values):
    index=np.ravel_multi_index(tuple(keys),shape)
    total=int(np.prod(shape))
    def bin_(v):
        assert v.shape==index.shape
        z=np.bincount(index,weights=v,minlength=total).reshape(shape)
        return z if v.dtype.kind=='f' else z.astype(np.int64)
    return dict(n=np.bincount(index,minlength=total).reshape(shape),**{k:bin_(v) for k,v in values.items()})


def summarize(row,ends,unit,tasks,cut,stop):
    g=classify(row,ends,unit,tasks,cut,stop)
    inv=g.pop('inverse')
    code=[g.pop(k) for k in ('window','task','kind')]
    roots=accumulate(code,(4,5,5),dict(**g,loss2=g['loss']**2))
    units=accumulate([code[0][inv],code[1][inv],unit],(4,5,4),
                     dict(loss=row['normalized'],mass=row['weight'],safety=row['safety'],
                          light=row['normalized']<.25))
    natural,erased,pending=ends
    fork=np.flatnonzero(natural+pending>1)
    slots=row['slots'][fork]
    born=buckets(row['when'][fork],cut,stop)
    split=accumulate([born,tasks[slots]],(4,5),
                     dict(copies=natural[fork]+pending[fork]-1,open=pending[fork]>0))
    assert np.array_equal(roots['paths'].sum(2),units['n'].sum(2))
    assert np.array_equal(roots['paths'],roots['n']+roots['extra'])
    assert np.array_equal(roots['natural'],roots['success']+roots['paths'])
    assert np.all(roots['n'][:,:,2:].sum(2)<=split['n'])
    assert np.all(roots['n'][:,:,4]<=split['open'])
    assert np.all(roots['n'][:3,:,4]==0)
    assert np.all(roots['success'][:,:,:3]==0)
    for k in ('loss','mass','safety'):
        np.testing.assert_allclose(roots[k].sum(2),units[k].sum(2),rtol=1.e-10)
    return dict(families=roots,terminal=units,forks=split)


def combine(ranks):
    a,b=ranks
    return {name:{k:(v+b[name][k]).tolist() for k,v in table.items()} for name,table in a.items()}


def run(root,n):
    assert n in (60,7000)
    tasks,_,p,_=inputs(root)
    reports={}
    for name in NAMES:
        d,proof=audit(name,n)
        seeds=[68,69]
        rows=rows_for(root,d,p,seeds)
        ends=outcomes(root,dict(d,seeds=seeds),rows)
        ranks=[]
        for row,ending,rank in zip(rows,ends,d['ranks'],strict=True):
            rec=root/'target20'/'search'/d['stem']/f"{d['arm']}-{rank['seed']}.pt"
            assert digest(rec)==rank['record']
            draws=load(rec)['draw_summary']
            version=np.searchsorted(draws['after'],row['birth'],side='left')
            q=draws['versions'].numpy()[version,row['slot']]
            unit=factors(p[row['slot']]/q,row['weight'])
            per=summarize(row,ending,unit,tasks,d['entropy_on']*32,d['ticks'])
            assert per['forks']['copies'].sum()==(rank['branches']['copies'] if name=='growtree' else 0)
            assert per['families']['n'].sum()==rank['unique_failed_starts']
            assert per['families']['paths'].sum()==rank['raw_failures']
            np.testing.assert_allclose(per['families']['loss'].sum(),rank['normalized_failure_weight'],rtol=2.e-7)
            ranks.append(per)
            del draws
        z=combine(ranks)
        t=d['total']
        assert np.array_equal(np.sum(z['families']['paths'],axis=(0,2)),np.array(t['by_task'])[:,2])
        assert np.sum(z['families']['safety'])==t['safety']
        assert start_ok(z,t)
        reports[name]=dict(audit=proof,stem=d['stem'],steps=t['steps'],cut=d['entropy_on']*32,
                           stop=d['ticks'],**z)
        del rows,ends
    return dict(updates=n,tasks=list(TASKS),windows=list(WINDOWS),families=list(KINDS),
                multiplier_twelfths=list(UNITS),reports=reports)


def start_ok(z,t):
    return (np.sum(z['families']['extra'])==t['failed']-t['unique_failed_starts']
            and np.sum(z['families']['n'])==t['unique_failed_starts'])


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,separators=(',',':')))
