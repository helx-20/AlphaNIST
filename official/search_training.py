"""Check a single independent training run and its declared sampling rule."""
from ast import literal_eval
from pathlib import Path
import json
import sys
import numpy as np

from joint_compare import verified
from light_report import run as audited, checkpoint, STEPS
from search_trial import Trial,SCORED,ONLINE,TUNED
from state_risk import load,digest,check_disjoint


def traces(trial,lines):
    starts=[v for v in lines if v.startswith('SEARCH_START ')]
    assert sorted(starts)==[f'SEARCH_START {trial.stem} {s} {trial.entropy} {trial.updates}' for s in trial.seeds]
    by={s:{} for s in trial.seeds}
    for v in lines:
        if v.startswith('SEARCH_TRACE '):
            _,seed,u,row=v.split(' ',3)
            seed,u=int(seed),int(u)
            r=literal_eval(row)
            assert len(r)==5 and u not in by[seed] and np.isfinite(r).all()
            assert all(isinstance(j,int) for j in r[:4]) and min(r)>=0
            assert r[0]==u*32*4096 and r[1]<=r[0]
            if trial.name in ('mean',*SCORED,*TUNED):
                factor=7 if trial.name in SCORED else 3
                assert r[2]<=r[3]<=r[2]*factor and r[2]>0 and r[4]>0
            else:
                assert r[2:]==[0,0,0.]
            by[seed][u]=r
    checks=list(range(200,trial.updates,200))+[trial.updates]
    for v in by.values():
        assert list(v)==checks
        delta=np.diff(list(v.values()),axis=0)
        assert (delta>=0).all() and (delta[:,0]>=delta[:,1]).all()
    return by,checks


def pair(left,right):
    assert left['arm']=='control' and left.get('name') not in ONLINE
    if right.get('name') in ONLINE:
        assert left['name']=='ordinary' and right['arm']=='control'
        assert all(r['history'] for r in right['ranks'])
    else:
        assert right['arm']=='tree'
    for k in ('start','updates','initial_lr','entropy','solver_faults'):
        assert left[k]==right[k],k
    assert left['model']['sha']!=right['model']['sha']
    assert len(left['ranks'])==len(right['ranks'])==2
    for a,b in zip(left['ranks'],right['ranks'],strict=True):
        for k in ('seed','bank','material','initial'):
            assert a[k]==b[k],k
    assert left['total']['steps']==right['total']['steps']==STEPS*left['updates']


def run(root,trial):
    log=Path(trial.stem+'.log')
    lines=log.read_text().splitlines()
    out=audited(root,trial.arm,trial.updates,trial=trial)
    series,points=traces(trial,lines)
    banks=[]
    for rank,seed in enumerate(trial.seeds):
        bank=load(trial.folder(root)/f'catalog-{trial.catalogs[rank]}.pt')
        for other in banks:
            check_disjoint(bank,other)
        banks.append(bank)
        if trial.name in ('mean',*SCORED,*TUNED):
            raw=load(trial.folder(root)/f'tree-{trial.updates}-{rank}.pt')['rows']
            for k,rec in series[seed].items():
                before=raw[(raw[:,0]<k*32)&(raw[:,0]%32!=0)]
                assert len(before)==rec[2] and int(before[:,7].sum())==rec[3]
            key='prefix_copies' if trial.name in SCORED else 'cuts'
            assert series[seed][points[-1]][3]==out['ranks'][rank]['forks'][key]
    rows=[]
    prev=np.zeros(5)
    for u in points:
        totals=np.sum([v[u] for v in series.values()],axis=0)
        n,over,events,copies=map(int,(totals-prev)[:4])
        change=float((totals-prev)[4])
        assert n>0 and 0<=over<=n
        p=verified(log,53000+trial.offset+u,offset=trial.offset)
        model=checkpoint(p,trial.offset+u,trial.entropy)
        rows.append(dict(updates=trial.offset+u,actions=n,over_cap=over,rate=over/n,
                         prefix_events=events,prefix_copies=copies,
                         mean_abs_change=change/events if events else None,
                         arm=model['arm_std'],grip=model['gripper_std'],sha=model['sha']))
        prev=totals
    assert rows[-1]['sha']==out['model']['sha'] and int(prev[0])==out['total']['steps']
    out.update(entropy=trial.entropy,name=trial.name,stem=trial.stem,trace=rows,
               log=digest(log),over_cap=int(prev[1]),over_fraction=float(prev[1]/prev[0]))
    return out


if __name__=='__main__':
    assert len(sys.argv) in (5,6)
    t=Trial(sys.argv[2],*map(int,sys.argv[3:]))
    print(json.dumps(run(Path(sys.argv[1]),t),indent=2,allow_nan=False))
