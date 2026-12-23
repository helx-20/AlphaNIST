"""A 3 by 3 development comparison on nine fixed policies and the same initial states."""
import json
from pathlib import Path
import sys

import numpy as np

from blend_starts import BLENDS
from five import TASKS
from online_starts import options
from parallel_report import signature
from score_split import rule
from search_outcomes import read
from search_scoring import SCREEN,contrasts
from search_trial import START,Trial
from state_risk import digest

SOURCES={
    51:('parallelStudy','aa89f0bd7ffe8db842b88e4a51448f2371a14968f912a3c8c3856a481e7fc0b1'),
    52:('variantStudy','21a8cdd8eef6de99866521098ced5c846f72d42b8ceac863017880327179cd28'),
    54:('memoryStudy','28e136c7d24e8ac87d711505073e7c71a2f0e69ec55bed7dace6e0f94b091fd2'),
    55:('blendStudy','1776e5864fea66d445c04ab069707ac04a5dfa9a99fc6d4ce676281555cc214c')}
# Rows: probability mass assigned using history. Columns: limit on replacement.
GRID=(('ordinary','thin','mass'),('mild','blendlow','widelow'),('history','blendhigh','widehigh'))
LOC=((51,52,52),(54,55,55),(51,55,55))


def identities():
    assert len({k for row in GRID for k in row})==9
    for i,row in enumerate(GRID):
        for j,k in enumerate(row):
            if j:
                assert rule(k)==(4//j,True)
            if i and j:
                assert BLENDS[k]==(4//j,i/4)
            elif i:
                assert options(k)==(i/4,300*32)


def fit(ys,slots,reps=5000):
    assert len(ys)==9 and slots.shape==(5,4096) and slots.dtype.kind in 'iu'
    assert all(y.shape==slots.shape and np.isin(y,[0,1]).all() for y in ys.values())
    y={k:v.astype(np.int8) for k,v in ys.items()}
    main={}
    raw={}
    for i in (1,2):
        for j in (1,2):
            k=GRID[i][j]
            a,b=GRID[i][0],GRID[0][j]
            main[k+'_vs_history']=y[k]-y[a]
            main[k+'_vs_split']=y[k]-y[b]
            z=main[k+'_vs_history']-(y[b]-y['ordinary'])
            assert np.array_equal(z,main[k+'_vs_split']-(y[a]-y['ordinary']))
            raw[k]=z
    raw['mean']=np.mean(list(raw.values()),0)
    # A four-cell contrast ranges from -2 through 2 per trial.
    vectors=dict(main)
    vectors.update({k:z/2 for k,z in raw.items()})
    diff=contrasts(np.stack(list(vectors.values()),-1)[None],slots[None],list(vectors),reps)
    for k,v in diff.items():
        scale=2 if k in raw else 1
        for row in v.values():
            row['pp']*=scale
            row['interval']=[a*scale for a in row['interval']]
        z=vectors[k]*scale
        assert abs(v['macro']['pp']-100*z.mean())<1.e-11
        v.update(net=float(z.sum()),net_by_task=z.sum(1).tolist())
        if scale==1:
            v.update(won=int((z==1).sum()),lost=int((z==-1).sum()))
    return diff


def run(root):
    identities()
    sources={}
    for number,(stem,sha) in SOURCES.items():
        path=Path(stem+'.json')
        assert digest(path)==sha
        q=json.loads(path.read_text())
        assert q['tasks']==list(TASKS) and q['start']==START
        sources[number]=q
    base=sources[51]
    ref=base['training']['ordinary']
    ev=base['evaluation']
    assert ev['seed']==8741 and ev['bank']==SCREEN
    outcomes={}
    table={}
    for i,row in enumerate(GRID):
        for j,k in enumerate(row):
            case=LOC[i][j]
            q=sources[case]
            tr=q['training'][k]
            test=q['evaluation']
            trial=Trial(k,66,1000)
            assert tr['stem']==trial.stem and tr['total']['steps']==262144000
            assert tr['updates']==1000 and tr['solver_faults']==tr['entropy']==0
            assert tr['initial_lr']==ref['initial_lr'] and signature(tr)==signature(ref)
            assert [v['seed'] for v in tr['ranks']]==[66,67]
            assert all(test[f]==ev[f] for f in ('seed','bank','initial','slots'))
            r=test['models'][k]
            assert r['sha']==tr['model']['sha']
            assert test['models']['ordinary']['record']==ev['models']['ordinary']['record']
            path=root/'transport50'/'review'/f'study{case}'
            y,_,idx=read(path,trial.stem,test,k)
            if not outcomes:
                slots=idx
            np.testing.assert_array_equal(idx,slots)
            outcomes[k]=(y==0)
            assert int(outcomes[k].sum())==r['success']
            table[k]=dict(source=case,model=r['sha'],record=r['record'],
                          history=i/4,capacity=j/4,training_failures=tr['total']['failed'],
                          failure_root_ess=tr['failure_root_ess'],success=r['success'],by_task=r['by_task'],
                          net=r['success']-ev['models']['ordinary']['success'])
    assert len({item['model'] for item in table.values()})==9
    d=fit(outcomes,slots)
    for k,a,b in (('blendlow','thin','split'),('blendhigh','thin','split'),
                  ('blendhigh','history','history'),('widehigh','history','history')):
        old=sources[55]['components'][k+'_minus_'+a]
        assert all(d[k+'_vs_'+b][s]==old[s] for s in old)
    return dict(inputs={stem:sha for stem,sha in SOURCES.values()},grid=GRID,bank=SCREEN,
                tasks=list(TASKS),slots=ev['slots'],trials=20480,arms=table,difference=d)


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
