"""Single-factor comparison after the same frozen-actor value fit."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from failure_compare import windows,cutoff_changes,durations
from failure_report import report
from five import TASKS
from joint_compare import verified
from light_curve import details
from matched import audit,compare,sha
from paired_causes import validation
from value_check import check_table
from warm_compare import CASES,spread,resolved,prefix
from warm_monitor import read

STEM='WarmZeroStableA'


def configuration(warm,zero):
    """Compare the saved runner and simulator configuration including all reward settings."""
    def text(model,f):
        return (model.parent/'params'/f).read_text().splitlines()
    a,b=[text(p,'agent.yaml') for p in (warm,zero)]
    assert a.count('  entropy_coef: 0.006')==b.count('  entropy_coef: 0.0')==1
    assert [x if x!='  entropy_coef: 0.006' else '  entropy_coef: 0.0' for x in a]==b
    def env(p):
        cfg=text(p,'env.yaml')
        assert sum(x.startswith('log_dir: ') for x in cfg)==1
        return [x for x in cfg if not x.startswith('log_dir: ')]
    assert env(warm)==env(zero)
    return dict(identical_agent_except='entropy_coef',identical_environment_except='log_dir',
                warm=.006,zero=0.)


def training(target):
    base=report(target,'control',1000,warm=True)
    zero=report(target,'control',1000,warm=True,zero=True)
    smoke=report(target,'control',36,warm=True,zero=True)
    assert zero['warm']==base['warm']==smoke['warm']
    assert zero['entropy_coef']==0. and smoke['steps']==9437184
    first=prefix(zero,base)
    first=dict(zero=first['warm'],warm=first['direct'],equal=first['equal'])
    paths=[resolved('warm'),Path(STEM+'.log')]
    metrics={}
    for key,path,run in zip(('warm','zero'),paths,(base,zero),strict=True):
        trace=read(path.read_text().splitlines(),10)
        policy=[]
        for u in range(200,1001,200):
            p=spread(verified(path,53000+u),u)
            line=trace[u//100-1]
            for field in ('arm_std','gripper_std'):
                assert abs(p[field]-line[field])<1.e-10
            policy.append(p)
        assert policy[-1]['sha']==run['model']
        metrics[key]=dict(trace=trace,points=policy,outcomes=windows(path,run),log=sha(path))
    cfg=configuration(*(verified(p,54000) for p in paths))
    return dict(parameters=cfg,release=base['warm'],initial_rollout=first,
                production_steps=zero['steps'],optimizer=zero['optimizer'],
                check=smoke['model'],ranks=zero['exposure']['ranks'],runs=metrics)


def run(root):
    tr=training(root/'target20')
    old=json.loads(Path(__file__).with_name('warmComparison.json').read_text())
    assert tr['release']==old['warm']['warm']
    bank=root/'validation8741'
    tags={**CASES,'zero':STEM+'-54000'}
    names=list(tags)
    paths=[resolved('start')]+[verified(resolved(k),54000) for k in names[1:-1]]
    paths.append(verified(Path(STEM+'.log'),54000))
    log=Path('quick-'+tags['zero']+'.log').read_text().splitlines()
    assert 'EVAL_VERIFIED '+STEM+' 54000' in log
    assert sum(x.startswith('EVAL_DONE 2560 ') for x in log)==8
    digest,stats,ys,slots=audit(bank,paths,list(tags.values()))
    assert old['bank']==digest
    outcomes={}
    lengths={}
    for k,path,y in zip(names,paths,ys,strict=True):
        tag=tags[k]
        source=bank/(tag+'.json')
        rows=json.loads(source.read_text())['trials']
        m=details(rows,stats[tag],spread(path,0 if k=='start' else 1000),y)
        m.update(validation_sha=sha(source),key=tag)
        t=np.asarray([r['length'] for r in rows]).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
        m['completion']=durations(t,y)
        if k!='zero':
            assert old['models'][k]==m
        if k in tr['runs']:
            assert tr['runs'][k]['points'][-1]==m['telemetry']
        outcomes[k]=m
        lengths[k]=t
    pairs={}
    changes={}
    for j,label in enumerate(names):
        for i,ref in enumerate(names[:j]):
            key=label+'_minus_'+ref
            gap=compare(ys[i],ys[j],slots)
            assert abs(gap['macro']['pp']-100*(outcomes[label]['success']-outcomes[ref]['success'])/20480)<1.e-10
            pairs[key]=gap
            if label=='zero':
                changes[key]=cutoff_changes(lengths[ref],lengths[label],ys[i],ys[j],slots)
            else:
                assert gap==old['paired'][key]
    causes=validation(bank,list(tags.values()),names,ys,slots,pairs)
    probe=check_table(json.loads((bank/(tags['zero']+'.json')).read_text())['trials'],
                      outcomes['zero']['completion'])
    return dict(tasks=list(TASKS),bank=digest,training=tr,models=outcomes,paired=pairs,
                causes=causes,cutoffs=changes,critic=probe)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    assert sys.argv[2] in ('train','evaluate')
    result=training(root/'target20') if sys.argv[2]=='train' else run(root)
    print(json.dumps(result,allow_nan=False,indent=2))
