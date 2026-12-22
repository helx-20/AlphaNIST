"""Engineering checks and same-host replication on four independent GPU pairs."""
import json
from pathlib import Path
import sys

import numpy as np
from five import TASKS
from joint_compare import verified
from search_scoring import audit, contrasts
from search_training import pair, run as train
from search_trial import Trial, START
from state_risk import digest

FIELDS=('seed','bank','material','initial')
METHODS=('ordinary','score','history','mean')


def signature(r):
    assert len(r['ranks'])==2
    return [{k:worker[k] for k in FIELDS} for worker in r['ranks']]


def compact(row):
    n=row['updates']
    assert row['start']==START and row['solver_faults']==row['entropy']==0
    assert row['total']['steps']==n*262144==sum(j['actions'] for j in row['trace'])
    assert row['total']['safety']+row['total']['timeout']==row['total']['failed']
    assert row['trace'][-1]['sha']==row['model']['sha']
    return dict(stem=row['stem'],log=row['log'],model=row['model'],updates=n,total=row['total'],
                ranks=signature(row),initial_lr=row['initial_lr'],entropy=row['entropy'],
                solver_faults=row['solver_faults'],
                prefix_events=sum(j['prefix_events'] for j in row['trace']),
                prefix_copies=sum(j['prefix_copies'] for j in row['trace']),
                failure_root_ess=row['coefficients']['any']['root_ess'])


def check_stage(stage,control,method):
    assert stage['final_audit_required'] is True
    assert stage['control']==control['stem'] and stage['method']==method['stem']
    assert stage['ranks']==signature(control)==signature(method)
    pair(control,method)


def read_report(folder,t):
    row=json.loads((folder/(t.stem+'.json')).read_text())
    assert row['stem']==t.stem and row['name']==t.name and row['updates']==t.updates
    assert digest(folder/(t.stem+'.log'))==row['log']
    assert [i['seed'] for i in row['ranks']]==list(t.seeds)
    return row


def engineering(folder,old):
    trials=[Trial('ordinary',966,36),Trial('score',966,36),Trial('history',966,128),
            Trial('ordinary',970,36),Trial('mean',970,36)]
    rows=[read_report(folder,t) for t in trials]
    initial=read_report(old,trials[0])
    assert signature(initial)==signature(rows[0])==signature(rows[1])==signature(rows[2])
    assert initial['initial_lr']==rows[0]['initial_lr']
    assert initial['model']['optimizer_steps']==rows[0]['model']['optimizer_steps']
    assert initial['model']['observations']==rows[0]['model']['observations']
    pair(rows[0],rows[1])
    path=folder/('stage-'+trials[-1].stem+'.json')
    check_stage(json.loads(path.read_text()),rows[3],rows[4])
    assert {v['bank'] for v in signature(initial)}.isdisjoint(v['bank'] for v in signature(rows[3]))
    return dict(start=START,engineering_only=True,stage=digest(path),previous=compact(initial),
                parallel=[compact(r) for r in rows])


def comparisons(outcomes,slots):
    assert set(outcomes)=={'start',*METHODS}
    assert slots.shape==(5,4096)
    assert all(y.shape==slots.shape and np.isin(y,[0,1]).all() for y in outcomes.values())
    delta={}
    for m in METHODS:
        for k in ('start','ordinary'):
            if k!=m:
                delta[m+'_minus_'+k]=outcomes[m].astype(np.int8)-outcomes[k].astype(np.int8)
    result=contrasts(np.stack(list(delta.values()),axis=-1)[None],slots[None],list(delta))
    for key,x in delta.items():
        r=result[key]
        r.update(won=int((x==1).sum()),lost=int((x==-1).sum()),net=int(x.sum()))
        assert r['won']-r['lost']==r['net']
        assert abs(100*r['net']/x.size-r['macro']['pp'])<1.e-10
    return result


def study(root):
    folder=root/'study51'
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    models={'start':('start',start)}
    training={}
    for name in METHODS:
        t=Trial(name,66,1000)
        r=train(root/'target20',t)
        assert json.loads(json.dumps(r,allow_nan=False))==read_report(Path('.'),t)
        if name!='ordinary':
            pair(training['ordinary'],r)
        training[name]=r
        p=verified(Path(t.stem+'.log'),54000)
        assert digest(p)==r['model']['sha']
        models[name]=(t.stem,p)
    for stem,_ in models.values():
        lines=Path('e51-'+stem+'.log').read_text().splitlines()
        assert sum(s.startswith('EVAL_DONE 2560 ') for s in lines)==8
        assert sum(s.startswith('EVAL_VERIFIED '+stem+' ') for s in lines)==1
    summary,y,slots=audit(folder,8741,models)
    return dict(start=START,development=True,replication_only=True,tasks=list(TASKS),
                training={k:compact(r) for k,r in training.items()},
                evaluation=summary,paired=comparisons(y,slots))


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='engineering':
        out=engineering(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        assert len(sys.argv)==3 and sys.argv[1]=='study'
        out=study(Path(sys.argv[2]))
    print(json.dumps(out,indent=2,allow_nan=False))
