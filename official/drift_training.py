"""Observed training transitions, retaining the fractional-weight source lane."""
from pathlib import Path
import json
import sys
import numpy as np

from drift_source import LOCK
from five import TASKS
from light_report import progress,STEPS
from search_trial import START,Trial
from state_risk import digest


def rates(x):
    assert x.shape==(5,4) and (x>=0).all() and (x[:,:-1]>=x[:,1:]).all()
    steps,done,failed,safety=map(int,x.sum(0))
    assert steps and done
    return dict(steps=steps,completed=done,failed=failed,safety=safety,timeout=failed-safety,
                safety_per_10k=10000*safety/steps,safety_per_completion=safety/done,
                safety_by_task=x[:,3].tolist(),steps_by_task=x[:,0].tolist())


def read(record,t):
    assert record['stem']==t.stem and record['name']==t.name and record['arm']==t.arm
    assert record['updates']==t.updates and record['entropy']==0 and record['solver_faults']==0
    if not t.offset:
        assert record['start']==START
    log=Path(t.stem+'.log')
    assert digest(log)==record['log']
    p=progress(log.read_text().splitlines(),t.arm,t.updates)
    if t.arm=='tree':
        assert record['fields']==['steps','completed','failed','safety']
        assert record['twelfths']==[3,6,12,16]
        a=np.array(p['LIGHT_BUCKETS'])
        assert np.array_equal(a.sum(0),record['bucket'])
    else:
        v=np.array(p['FIVE_WINDOW'])
        a=v[:,:,(0,1,2,3)].copy()
        a[:,:,2]=a[:,:,1]-a[:,:,2]
        a=a[:,None]
    assert a[:,:,:,0].sum()==STEPS*t.updates
    return a.reshape(t.updates//1000,10,*a.shape[1:]).sum(1)


def window(c,m):
    ordinary=rates(c.sum(0))
    branches=rates(m[:2].sum(0))
    rest=rates(m[2:].sum(0))
    all_steps=rates(m.sum(0))
    assert ordinary['steps']==all_steps['steps']==STEPS*1000
    ratio=lambda b:branches['safety_per_10k']/b['safety_per_10k']
    return dict(ordinary=ordinary,all_mean=all_steps,including_split_sources=branches,
                unsplit=rest,safety_per_step_vs_ordinary=ratio(ordinary),
                safety_per_step_vs_unsplit=ratio(rest),step_share=branches['steps']/all_steps['steps'])


def run(full):
    here=Path(__file__).parent
    sel=json.loads((here/'choice45.json').read_text())
    assert digest(here/'choice45.json')==LOCK and sel['method']=='mean'
    assert digest(here/'searchScreen.json')==sel['screen']
    s=json.loads((here/'searchScreen.json').read_text())['training']
    prior=json.loads((here/'confirm45.json').read_text())
    assert prior['lock']==LOCK and prior['plan']['first_seeds']==[70,72]
    a=prior['training']
    stages=[(66,0,s['ordinary'],s['mean']),(70,0,a['c1'],a['m1']),(72,0,a['c2'],a['m2'])]
    if full:
        ext=json.loads(Path('extensionTraining.json').read_text())
        assert ext['lock']==LOCK and ext['method']=='mean' and ext['smoke']['passed']
        c,m=(ext['training'][k]['stage'] for k in ('ordinary','mean'))
        assert c['start']==s['ordinary']['model']['sha'] and m['start']==s['mean']['model']['sha']
        stages.append((68,1000,c,m))
    results=[]
    for first,offset,c,m in stages:
        n=5000 if offset else 1000
        control=read(c,Trial('ordinary',first,n,offset))
        mean=read(m,Trial('mean',first,n,offset))
        for j,(x,y) in enumerate(zip(control,mean,strict=True)):
            results.append(dict(worker_pair=[first,first+1],end=53000+offset+1000*(j+1),
                                logs=[c['log'],m['log']],**window(x,y)))
    return dict(tasks=list(TASKS),lock=LOCK,includes_extension=full,windows=results)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('short','full')
    print(json.dumps(run(sys.argv[1]=='full'),allow_nan=False,indent=2))
