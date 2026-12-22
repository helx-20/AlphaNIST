"""Bind repeated development trials to the original matched worker pairs and evaluation devices."""
from pathlib import Path
import json
import re
import hashlib
import sys

from five_report import summarize
from joint_compare import verified
from paired_development import (BASELINE, BANKS, CANDIDATES, REF, SEEDS,
                                directory, labels, prepare, reference, study, validate)
from parallel_report import LAB, EVALUATOR, provenance, check_stage
from search_trial import START, Trial
from state_risk import digest


def coordinates(w,order,code):
    assert 13<=w<30 and type(w) is int and re.fullmatch(r'[0-9a-f]{40}',code)
    jobs={}
    for i,(k,(name,s)) in enumerate(labels(order).items()):
        t=Trial(name,s,1000)
        assert t.entropy==0 and t.control.name=='ordinary' and t.catalogs==(s,s+1)
        assert t.name.isalpha() and t.name.islower()
        jobs[k]=dict(stem=t.stem,control=t.control.stem,training_gpu=2*i,
                     evaluation_gpus=[2*j+int(k[1])-1 for j in range(len(BANKS))])
    return dict(wave=w,order=list(order),code=code,baseline=BASELINE,lab=LAB,
                evaluator=EVALUATOR,start=START,workers=list(SEEDS),banks=list(BANKS),jobs=jobs)


def resolve(w):
    from paired_groups import GROUPS
    order,code=GROUPS[w]
    return coordinates(w,order,code)


def verify_banks(folder,base):
    for i,s in enumerate(BANKS):
        src=folder/str(s)
        record=base['evaluations'][i]
        assert record['seed']==s
        assert digest(src/'bank.pt')==record['bank']==(src/'bank.sha').read_text().strip()
        for k in REF:
            assert digest(src/(k+'.json'))==record['models'][k]['record']
            assert digest(src/(k+'-summary.json'))==base['host']['tests'][i][k]['summary']


def fingerprint(cfg):
    body=json.dumps(cfg,indent=2,allow_nan=False).encode()
    return hashlib.sha256(body).hexdigest()


def create(root,w):
    cfg=resolve(w)
    for x in cfg['jobs'].values():
        for suffix in ('.json','.log'):
            assert not Path(x['stem']+suffix).exists()
        assert not (root/'target20'/'search'/x['stem']).exists()
    folder=prepare(root,w)
    verify_banks(folder,reference())
    path=folder/'plan.json'
    with path.open('x') as out:
        json.dump(cfg,out,indent=2,allow_nan=False)
    assert digest(path)==fingerprint(cfg)
    return digest(path)


def locked(root,w,stamp):
    folder=directory(root,w)
    f=folder/'plan.json'
    assert re.fullmatch('[0-9a-f]{64}',stamp) and stamp==digest(f)
    cfg=json.loads(f.read_bytes())
    assert cfg==resolve(w) and stamp==fingerprint(cfg)
    return folder,cfg


def endpoint(root,w,stamp,k,s,g):
    folder,cfg=locked(root,w,stamp)
    base=reference()
    assert k in CANDIDATES and s in BANKS and g==cfg['jobs'][k]['evaluation_gpus'][BANKS.index(s)]
    ref='c'+k[1]
    i=BANKS.index(s)
    assert g==base['host']['tests'][i][ref]['gpu']
    label,seed=labels(cfg['order'])[k]
    t=Trial(label,seed,1000)
    pre=cfg['jobs'][k]
    run=Path(t.stem+'.log')
    provenance(run.read_text().splitlines(),t,gpu=pre['training_gpu'],base=cfg['code'])
    summary=json.loads(Path(t.stem+'.json').read_bytes())
    assert summary['log']==digest(run) and summary['stem']==t.stem
    assert summary['updates']==1000 and summary['total']['steps']==262144000
    assert summary['entropy']==summary['solver_faults']==0
    check_stage(json.loads(Path('stage-'+t.stem+'.json').read_bytes()),base['training'][ref],summary)
    model=verified(run,54000)
    assert digest(model)==summary['model']['sha']
    bank=folder/str(s)/'bank.pt'
    assert digest(bank)==base['evaluations'][i]['bank']==bank.with_suffix('.sha').read_text().strip()
    return model


def validate_host(data,cfg):
    assert cfg==coordinates(data['wave'],data['order'],data['host']['code'])
    host=data['host']
    assert host['plan']==fingerprint(cfg)
    assert set(host['training'])==set(CANDIDATES) and len(host['tests'])==len(BANKS)
    fingerprints=set()
    def remember(x):
        assert re.fullmatch(r'[0-9a-f]{64}',x) and x not in fingerprints
        fingerprints.add(x)
    for k,r in cfg['jobs'].items():
        assert host['training'][k]['gpu']==r['training_gpu']
        remember(host['training'][k]['stage'])
        assert data['training'][k]['stem']==r['stem']
        for i,g in enumerate(r['evaluation_gpus']):
            test=host['tests'][i]
            assert set(test)==set(CANDIDATES) and test[k]['gpu']==g
            remember(test[k]['log'])
            assert re.fullmatch('[0-9a-f]{64}',test[k]['summary'])
    assert len(fingerprints)==20


def score(root,w,stamp):
    folder,cfg=locked(root,w,stamp)
    verify_banks(folder,reference())
    result=study(root,w,cfg['order'],cfg['code'])
    result['host']['plan']=stamp
    validate_host(result,cfg)
    for i,s in enumerate(BANKS):
        current=folder/str(s)
        for k in CANDIDATES:
            name=f'dev{w}-{s}-{k}'
            log=Path(name+'.log')
            record=result['host']['tests'][i][k]
            assert [line for line in log.read_text().splitlines() if line.startswith('DEV_PLAN ')]==[
                f'DEV_PLAN {name} {stamp}']
            assert digest(log)==record['log']
            data=json.loads((current/(k+'.json')).read_bytes())
            assert json.loads((current/(k+'-summary.json')).read_bytes())==summarize(data)
    validate(result,reference(),cfg['order'])
    return result


if __name__=='__main__':
    _,root,cmd,w,*args=sys.argv
    root,w=Path(root),int(w)
    if cmd=='create':
        assert not args
        print(create(root,w))
    elif cmd=='model':
        stamp,k,s,g=args
        print(endpoint(root,w,stamp,k,int(s),int(g)))
    elif cmd=='study':
        stamp,=args
        print(json.dumps(score(root,w,stamp),indent=2,allow_nan=False))
    else:
        raise ValueError(cmd)
