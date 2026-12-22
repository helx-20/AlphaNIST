"""Engineering checks and same-host replication on four independent GPU pairs."""
import hashlib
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


LAB='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
BASE='7b3b19985b73c1f0c5f6142b74d102e3c3483237'
EVALUATOR='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
GPU=dict(ordinary=0,start=1,score=2,history=4,mean=6)
JOBS='dd2830912e058b2896a950feff3bdb865fac2b87a866519109949b27eee79012'
PREVIOUS_LOG='870fb0094f5cd83fc3f6e6902258555a4158592db943a1534307b3910bd7ef32'


def exact(lines,key,value):
    assert [x for x in lines if x.split(maxsplit=1)[:1]==[key]]==[value]


def path_check(job,name,stamp):
    assert job.name==name and job.is_absolute()
    assert hashlib.sha256(str(job.parent).encode()).hexdigest()==stamp


def provenance(lines,t,stamp=JOBS,*,gpu=None,base=BASE):
    g=GPU[t.name] if gpu is None else gpu
    exact(lines,'HOST_RUN',f'HOST_RUN {t.stem} {g} {g+1} {LAB} {base}')
    checkpoints=[]
    for line in lines:
        if not line.startswith('VERIFIED '):
            continue
        _,path,ticks,_=line.split()
        model=Path(path)
        assert model.parent.name.endswith('_five_4096_0')
        assert model.parents[1].parts[-3:]==('logs','rsl_rl','nist')
        path_check(model.parents[4],t.stem,stamp)
        checkpoints.append(int(ticks))
        assert model.name==f'model_{53000+int(ticks)//32}.pt'
    expected=[u*32 for u in [*range(200,t.updates,200),t.updates]]
    assert checkpoints==expected


def evaluation_log(lines,name,stem,sha,bank,record,summary,stamp=JOBS,*,gpu=None,base=BASE,prefix='e51-'):
    g=GPU[name] if gpu is None else gpu
    starts=[v for v in lines if v.startswith('HOST_EVAL ')]
    assert len(starts)==1
    job=Path(starts[0].split()[-1])
    path_check(job,prefix+stem,stamp)
    exact(lines,'HOST_EVAL',f'HOST_EVAL {stem} {g} {LAB} {base} {EVALUATOR} {sha} {bank} {job}')
    exact(lines,'EVAL_FILES',f'EVAL_FILES {stem} {record} {summary}')
    exact(lines,'EVAL_VERIFIED',f'EVAL_VERIFIED {stem} {g}')
    assert sum(s.startswith('EVAL_DONE 2560 ') for s in lines)==8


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


def read_report(folder,t,*,previous=False):
    row=json.loads((folder/(t.stem+'.json')).read_text())
    assert row['stem']==t.stem and row['name']==t.name and row['updates']==t.updates
    p=folder/(t.stem+'.log')
    assert digest(p)==row['log']
    if previous:
        assert row['log']==PREVIOUS_LOG
    else:
        provenance(p.read_text().splitlines(),t)
    assert [i['seed'] for i in row['ranks']]==list(t.seeds)
    return row


def engineering(folder,old):
    trials=[Trial('ordinary',966,36),Trial('score',966,36),Trial('history',966,128),
            Trial('ordinary',970,36),Trial('mean',970,36)]
    rows=[read_report(folder,t) for t in trials]
    initial=read_report(old,trials[0],previous=True)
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


def comparisons(outcomes,slots,*,methods=METHODS):
    assert 'ordinary' in methods and len(set(methods))==len(methods)
    assert set(outcomes)=={'start',*methods}
    assert slots.shape==(5,4096)
    assert all(y.shape==slots.shape and np.isin(y,[0,1]).all() for y in outcomes.values())
    delta={}
    for m in methods:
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
    summary,y,slots=audit(folder,8741,models)
    for name,(stem,model) in models.items():
        log=Path('e51-'+stem+'.log')
        record=summary['models'][name]
        evaluation_log(log.read_text().splitlines(),name,stem,digest(model),summary['bank'],
                       record['record'],digest(folder/(stem+'-summary.json')))
        record.update(log=digest(log),gpu=GPU[name])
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
