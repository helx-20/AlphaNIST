"""Which complete training starts were actually selected for branching?"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from light_report import forks
from refresh_coverage import ledger,N,TICKS,BOUNDARIES
from refresh_training import NAMES
from state_risk import digest,load


def first_events(root,record):
    """Before the first split a source has 12 units. Later splits have 6."""
    folder=root/'target20'/'search'/record['stem']
    chunks=[]
    for rank,p in enumerate(record['ranks']):
        f=folder/f'tree-5000-{rank}.pt'
        assert digest(f)==p['split']
        fork=load(f)
        original=load(folder/f'tree-{68+rank}.pt')['slots']
        summary,_=forks(fork,rank,TICKS,original['cells'],original,'mean')
        assert summary==p['forks']
        # Keep only integer fields. The predicted score is not a probability weight.
        tick,t,age,slot,n,before,extra=fork['rows'][:,[0,1,2,3,4,5,7]].numpy().astype(np.int64).T
        assert np.all(extra==n-1)
        chunks.append(np.column_stack([tick-age,slot+rank*8192,t,n,before,age]))
    return np.concatenate(chunks)


def capacities(fork,failed):
    """Count children by weight within rank, original tick and slot.

    A key can refer to more than one contemporaneous start. Only sum capacities
    at that level. Distinct failed openings always use the original lane ID.
    """
    born,slot,task,n,before,age=fork.T
    assert np.all((born>=0)&(born<TICKS)&(slot>=0)&(slot<16384))
    assert np.all((task>=0)&(task<5)&(age>0)&(age<350))
    assert np.all(((before==12)&np.isin(n,[2,4]))|((before==6)&(n==2)))
    roots=failed[:,1].astype(np.int64)
    ids=failed[:,2].astype(np.int64)
    w=failed[:,4]
    assert np.isin(w,[.25,.5]).all()
    start=roots//N%(TICKS+1)
    assert np.all(roots//((TICKS+1)*N)==ids//8192)
    key=np.r_[born*16384+slot,start*16384+ids]
    _,inv=np.unique(key,return_inverse=True)
    a,b=inv[:len(fork)],inv[len(fork):]
    length=int(inv.max())+1
    def count(index,mask):
        return np.bincount(index[mask],minlength=length)
    two=count(a,(before==12)&(n==2))
    four=count(a,n==4)
    again=count(a,before==6)
    half=2*two-again
    quarter=4*four+2*again
    assert (half>=0).all() and np.array_equal(quarter+2*half,4*(two+four))
    assert (count(b,w==.5)<=half).all() and (count(b,w==.25)<=quarter).all()
    _,first=np.unique(roots,return_index=True)
    assert (np.bincount(b[first],minlength=length)<=two+four).all()
    assert int(half.sum()+quarter.sum())==int((before==12).sum()+(n-1).sum())
    return int(((two+four)>1).sum())


def summary(fork,failed,untouched):
    n,before,age=fork[:,3:].T
    first=before==12
    selected=int(first.sum())
    copies=int((n-1).sum())
    assert selected>0 and len(failed)<=selected+copies
    units=np.rint(12*failed[:,4]).astype(int)
    assert np.isin(units,[3,6]).all()
    def group(safe):
        keep=failed[:,3]==safe
        f=failed[keep]
        roots=len(np.unique(f[:,1]))
        mass=int(units[keep].sum())/12
        assert mass<=roots<=selected and roots<=len(f)<=4*roots
        other=untouched[untouched[:,3]==safe]
        other_units=np.rint(12*other[:,4]).astype(int)
        assert np.isin(other_units,[12,16]).all()
        outside_mass=int(other_units.sum())/12
        assert len(np.unique(other[:,1]))==len(other)
        return dict(paths=len(f),starts=roots,additional_paths=len(f)-roots,
                    paths_per_selected=len(f)/selected,hit_rate=roots/selected,
                    mass=mass,mass_per_selected=mass/selected,
                    outside_paths=len(other),outside_mass=outside_mass,
                    share_of_failed_starts=roots/(roots+len(other)) if roots+len(other) else None,
                    share_of_mass=mass/(mass+outside_mass) if mass+outside_mass else None)
    safe=group(1)
    late=group(0)
    assert safe['mass']+late['mass']<=selected
    return dict(selected=selected,four=int((n==4).sum()),repeated=int((before==6).sum()),copies=copies,
                children=selected+copies,mean_first_age=float(age[first].mean()),
                safety=safe,timeout=late)


def profile(fork,covered,start,stop):
    """Include only births with room for all 350 actions before this window ends."""
    rows,tasks,tick,born=covered
    assert 0<=start<stop<=TICKS and stop-start>=350
    use=(fork[:,0]>=start)&(fork[:,0]+350<=stop)
    split=fork[use]
    valid=(born>=start)&(born+350<=stop)
    assert (tick[valid]<stop).all()
    child=valid&(rows[:,4]<1)
    rest=valid&~child
    assert not np.intersect1d(rows[child,1],rows[rest,1]).size
    collisions=capacities(split,rows[child])
    total=summary(split,rows[child],rows[rest])
    parts={}
    for i,name in enumerate(TASKS):
        parts[name]=summary(split[split[:,2]==i],rows[child&(tasks==i)],rows[rest&(tasks==i)])
    for k in ('selected','four','repeated','copies','children'):
        assert sum(v[k] for v in parts.values())==total[k]
    for cause in ('safety','timeout'):
        for k in ('paths','starts','additional_paths','mass','outside_paths'):
            assert sum(v[cause][k] for v in parts.values())==total[cause][k]
        assert total[cause]['paths']+total[cause]['outside_paths']==int((valid&(rows[:,3]==(cause=='safety'))).sum())
    for cause in ('safety','timeout'):
        group=total[cause]
        assert abs(sum(v[cause]['outside_mass'] for v in parts.values())-group['outside_mass'])<1.e-7
    return dict(first_born=start,last_born=stop-350,keys_with_multiple_starts=collisions,
                total=total,by_task=parts)


def run(root):
    file=Path('refreshTraining54.json')
    report=json.loads(file.read_bytes())
    arms={}
    for name in ('fixed','fresh'):
        p=Path(NAMES[name]+'.json')
        assert digest(p)==report['training'][name]['training']
        record=json.loads(p.read_bytes())
        assert record['solver_faults']==0 and record['arm']=='tree'
        covered=ledger(root,record)
        fork=first_events(root,record)
        arms[name]={k:profile(fork,covered,start*32,end*32)
                    for k,(start,end) in BOUNDARIES.items()}
    rates={}
    for label in BOUNDARIES:
        rates[label]={}
        for name in arms:
            t=arms[name][label]['by_task']
            rates[label][name]={k:float(np.mean([z['safety'][k] for z in t.values()]))
                                for k in ('hit_rate','mass_per_selected','share_of_failed_starts','share_of_mass')}
    return dict(source=digest(file),tasks=list(TASKS),arms=arms,task_means=rates)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
