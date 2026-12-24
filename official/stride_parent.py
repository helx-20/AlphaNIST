"""Bind each official continuation to its own audited, still entropy-on parent."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

SIM='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
FIRST='981acb3416e6c8e33ef1d9abf23be65a5621470d'
LEGACY='c8530aaad2414acd088af53db8ab15f0c434920bdb91d55c9af855512d49fbc3'
PILOT=36
BUDGET=4000


def phase(age):
    assert type(age) is int and age>=69000 and (age-69000)%BUDGET==0
    seed=72+(age-69000)//2000
    return dict(age=age,first=seed,job=f'AdaptiveLongS{seed-2}U{10000 if age==69000 else BUDGET}',
                steps=20*(age+1),count=8388739072+(age-53000)*262144)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def validate(d):
    cfg=phase(d['age'])
    seed=cfg['first']
    assert d['stem']==cfg['job'] and d['seeds']==[seed-2,seed-1] and d['sim']==SIM
    assert d['solver_faults']==d['entropy_off']==0
    assert d['entropy_on']==(10000 if d['age']==69000 else BUDGET)
    assert d['model']['observations']==cfg['count'] and d['model']['optimizer_steps']==cfg['steps']
    assert math.isfinite(d['lr']) and 9.9999997e-6<=d['lr']<=.010001
    assert re.fullmatch('[a-f0-9]{40}',d['code'])
    if d['age']==69000:
        assert d['code']==FIRST and d['parent']==LEGACY
    assert set(d['config'])=={'params/agent.yaml','params/env.yaml'}
    vals=[d[k] for k in ('report','prefix','log','pilot','parent','record')]
    vals.extend([d['model']['sha'],*d['config'].values()])
    assert len(set(vals))==len(vals) and all(re.fullmatch('[0-9a-f]{64}',v) for v in vals)
    return cfg


def compare(a,b,report,record):
    """a is the full training audit, b comes from the independently verified transfer."""
    for k,v in b.items():
        if k not in ('model','config','log'):
            assert a[k]==v,k
    age=a['age']
    cfg=phase(age)
    assert b['log']==a['prefix'] and a['log']!=a['prefix']
    n=a['entropy_on']
    assert [v['age'] for v in a['checkpoints']]==list(range(age-n+200,age+1,200))
    assert a['checkpoints'][-1]==dict(age=age,**b['model'])
    assert a['total']['steps']==n*262144
    assert [x['at'] for x in a['windows']]==list(range(age-n+100,age+1,100))
    assert len(a['repeated_start'])==2
    fields=('age','stem','code','sim','seeds','solver_faults','entropy_on','entropy_off',
            'parent','pilot','lr','log','prefix')
    d={k:a[k] for k in fields}
    d.update(model=b['model'],config=b['config'],report=report,record=record)
    assert validate(d)==cfg
    return d


def receive(root,age,archive):
    cfg=phase(age)
    group='span69' if age==69000 else 'stride'+str(age//1000)
    folder=root/'transport50'/'review'/group/str(age)/'adaptiveLong_five_4096_0'
    report=archive/(cfg['job']+'.json')
    record=folder/'record.json'
    a=json.loads(report.read_bytes())
    b=json.loads(record.read_bytes())
    assert a['age']==age
    d=compare(a,b,digest(report),digest(record))
    assert digest(folder/f'model_{age}.pt')==d['model']['sha']
    assert digest(folder/'pilot.json')==d['pilot'] and digest(folder/'prefix.log')==d['prefix']
    for file,h in d['config'].items():
        assert digest(folder/file)==h
    if age>69000:
        old=archive/f'strideParent{age//1000-4}.json'
        prior=json.loads(old.read_bytes())
        assert validate(prior)['age']==age-BUDGET
        assert d['parent']==prior['model']['sha'] and a['parent_report']==prior['report']
    return d


def check_path(path,sheet,d):
    """Check the checkpoint, parameter files and the previous job's own log on the training host."""
    cfg=validate(d)
    assert path.name==f"model_{cfg['age']}.pt"
    assert path.parent.parts[-5:-1]==(cfg['job'],'logs','rsl_rl','nist')
    assert path.parent.name.endswith('_five_4096_0') and digest(path)==d['model']['sha']
    for key,value in d['config'].items():
        assert digest(path.parent/key)==value
    assert sheet.name==cfg['job']+'.json' and digest(sheet)==d['report']
    log=sheet.with_suffix('.log')
    assert digest(log)==d['log']
    a=json.loads(sheet.read_bytes())
    assert a['prefix']==d['prefix'] and a['log']==d['log']
    assert a['checkpoints'][-1]==dict(age=cfg['age'],**d['model'])
    assert all(a[k]==d[k] for k in ('lr','age','stem','seeds','entropy_off','entropy_on','solver_faults','code'))
    hit,=[x for x in log.read_text().splitlines() if x.startswith('VERIFIED ') and x.split()[1]==str(path)]
    assert int(hit.split()[2])==d['entropy_on']*32
    return a['checkpoints'][-1]


if __name__=='__main__':
    root,age=sys.argv[1:]
    print(json.dumps(receive(Path(root),int(age),Path(__file__).resolve().parent),indent=2,allow_nan=False))
