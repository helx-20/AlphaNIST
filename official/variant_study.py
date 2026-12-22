"""Fixed slate against the second node's pinned ordinary training and evaluation."""
from pathlib import Path
import json
import sys

from five import TASKS
from joint_compare import verified
from parallel_report import compact,provenance,evaluation_log,read_report,comparisons
from score_split import SWEEP,scales,rule
from search_scoring import SCREEN,audit
from search_trial import Trial,START,SAFETY
from search_training import pair,run as train
from state_risk import digest


BASELINE='aa89f0bd7ffe8db842b88e4a51448f2371a14968f912a3c8c3856a481e7fc0b1'
BRANCH='1a08587623469ed03de48000a40f8edddd53d389'
RMS='9ea87346ff54aad16355fbedb0add1c9aa7a95a5'
SLATE=('quarter','mass','thin','rms')
GPUS=dict(quarter=0,mass=4,thin=6,rms=2)
SEEDS=[82,84]
BANKS=[2454000,2454100,2454200,2454300]


def nominate(counts):
    assert set(counts)=={'ordinary',*SLATE}
    assert all(type(n) is int and 0<=n<=20480 for n in counts.values())
    net={k:counts[k]-counts['ordinary'] for k in SLATE}
    best=max(SLATE,key=net.__getitem__)
    return net,best if net[best]>0 else None


def check_training(folder,t):
    """Use the header actually loaded for training. RMS was added after the other launches."""
    r=json.loads((folder/(t.stem+'.json')).read_text())
    path=folder/(t.stem+'.log')
    assert r['log']==digest(path)
    assert r['stem']==t.stem and r['name']==t.name and r['updates']==t.updates
    assert [i['seed'] for i in r['ranks']]==list(t.seeds)
    assert r['entropy']==t.entropy==0 and r['start']==START
    base=RMS if t.name=='rms' else BRANCH
    provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=base)
    if t.name=='rms':
        from slot_advantage import ready
        for rank in r['ranks']:
            seen=[s['first'] for s in rank['history']]
            expected=[0]+[ready(j) for j in range(1,t.updates//50+1) if ready(j)<=32*t.updates]
            assert seen==expected and len(seen)>1
    else:
        assert (r['reset_divisor'],r['divide_by_path'])==rule(t.name)
        assert r['scale_sha']==SWEEP and r['score_scales']==scales()
        assert r['path_limit']==32 and r['period']==1
    compact(r)
    return r


def check_baseline(report,training,record):
    assert report['development'] and report['replication_only']
    assert report['evaluation']['bank']==SCREEN and report['start']==START
    assert compact(training)==report['training']['ordinary']
    for k in ('start','ordinary'):
        prior=report['evaluation']['models'][k]
        assert record[k]=={a:b for a,b in prior.items() if a not in ('log','gpu')}


def engineering(folder):
    ref=read_report(folder,Trial('ordinary',966,36))
    history=read_report(folder,Trial('history',966,128))
    table={'ordinary':compact(ref),'history':compact(history)}
    for method in SLATE:
        t=Trial(method,966,128 if method=='rms' else 36)
        r=check_training(folder,t)
        if method=='rms':
            assert all(r[k]==history[k] for k in ('start','entropy','updates','initial_lr','solver_faults'))
            assert compact(r)['ranks']==compact(history)['ranks']
            assert r['total']['steps']==history['total']['steps']
        else:
            pair(ref,r)
        table[method]=compact(r)
    return table


def study(root):
    folder=root/'study52'
    stamp=Path('parallelStudy.json')
    assert digest(stamp)==BASELINE
    reference=json.loads(stamp.read_text())
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    models={'start':('start',start)}
    training={}
    source={}
    for name in ('ordinary',*SLATE):
        t=Trial(name,66,1000)
        r=json.loads(json.dumps(train(root/'target20',t),allow_nan=False))
        file=Path(t.stem+'.json')
        source[name]=digest(file)
        if name=='ordinary':
            assert r==read_report(Path('.'),t)
        else:
            assert r==check_training(Path('.'),t)
            pair(training['ordinary'],r)
        training[name]=r
        model=verified(Path(t.stem+'.log'),54000)
        assert digest(model)==r['model']['sha']
        models[name]=(t.stem,model)
    summary,y,slots=audit(folder,8741,models)
    check_baseline(reference,training['ordinary'],summary['models'])
    for name,(stem,model) in models.items():
        r=summary['models'][name]
        if name in SLATE:
            path=Path('e52-'+stem+'.log')
            evaluation_log(path.read_text().splitlines(),name,stem,digest(model),summary['bank'],
                           r['record'],digest(folder/(stem+'-summary.json')),gpu=GPUS[name],
                           base=RMS,prefix='e52-')
            r.update(log=digest(path),gpu=GPUS[name])
        else:
            r.update(reference['evaluation']['models'][name])
    net,nominee=nominate({k:summary['models'][k]['success'] for k in training})
    paired=comparisons(y,slots,methods=('ordinary',*SLATE))
    for k,val in net.items():
        assert val==paired[k+'_minus_ordinary']['net']
    return dict(start=START,selection_only=True,tasks=list(TASKS),baseline=BASELINE,
                order=list(SLATE),training={k:compact(r) for k,r in training.items()},
                reports=source,evaluation=summary,paired=paired,net=net,nomination=nominee)


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))
