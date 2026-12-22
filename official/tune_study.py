"""Compare schedule changes to a pinned control on the same node and development data."""
from pathlib import Path
import json
import sys

from five import TASKS
from joint_compare import verified
from parallel_report import compact,provenance,evaluation_log,read_report,comparisons
from search_scoring import audit
from search_trial import Trial,START
from search_training import pair,run as train
from state_risk import digest
from light_split import schedule
from variant_study import BASELINE,check_baseline


CODE='5234826e6eaa3bc488701aa05bbd0831d599ccd9'
CONFIG={'pulse':(4,100),'sparse':(16,100),'narrow':(8,200),'broad':(8,50)}
SLATE=tuple(CONFIG)
GPUS=dict(pulse=0,sparse=4,narrow=6,broad=2)
SEEDS=[86,88]
BANKS=[2455000,2455100,2455200,2455300]


def pick(counts,order):
    assert len(order)==len(set(order))==4
    assert set(counts)=={'ordinary',*order}
    assert all(type(n) is int and 0<=n<=20480 for n in counts.values())
    net={k:counts[k]-counts['ordinary'] for k in order}
    best=max(order,key=net.__getitem__)
    return net,best if net[best]>0 else None


def nominate(counts):
    return pick(counts,SLATE)


def check_training(folder,t):
    r=json.loads((folder/(t.stem+'.json')).read_text())
    path=folder/(t.stem+'.log')
    assert r['log']==digest(path)
    assert r['stem']==t.stem and r['name']==t.name and r['updates']==t.updates
    assert [i['seed'] for i in r['ranks']]==list(t.seeds)
    assert r['entropy']==t.entropy==0 and r['start']==START
    assert (r['period'],r['quota'])==CONFIG[t.name]==schedule(t.name)
    provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=CODE)
    c=compact(r)
    assert 0<c['prefix_events']<=c['prefix_copies']<=3*c['prefix_events']
    return r


def smoke(folder,order,check):
    ref=read_report(folder,Trial('ordinary',966,36))
    table={'ordinary':compact(ref)}
    for method in order:
        r=check(folder,Trial(method,966,36))
        pair(ref,r)
        table[method]=compact(r)
    return table


def engineering(folder):
    return smoke(folder,SLATE,check_training)


def compare(root,num,order,gpus,code,check):
    folder=root/f'study{num}'
    stamp=Path('parallelStudy.json')
    assert digest(stamp)==BASELINE
    reference=json.loads(stamp.read_text())
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    models={'start':('start',start)}
    training={}
    source={}
    for name in ('ordinary',*order):
        t=Trial(name,66,1000)
        r=json.loads(json.dumps(train(root/'target20',t),allow_nan=False))
        file=Path(t.stem+'.json')
        source[name]=digest(file)
        if name=='ordinary':
            assert r==read_report(Path('.'),t)
        else:
            assert r==check(Path('.'),t)
            pair(training['ordinary'],r)
        training[name]=r
        model=verified(Path(t.stem+'.log'),54000)
        assert digest(model)==r['model']['sha']
        models[name]=(t.stem,model)
    summary,y,slots=audit(folder,8741,models)
    check_baseline(reference,training['ordinary'],summary['models'])
    for name,(stem,model) in models.items():
        r=summary['models'][name]
        if name in order:
            path=Path(f'e{num}-'+stem+'.log')
            evaluation_log(path.read_text().splitlines(),name,stem,digest(model),summary['bank'],
                           r['record'],digest(folder/(stem+'-summary.json')),gpu=gpus[name],
                           base=code,prefix=f'e{num}-')
            r.update(log=digest(path),gpu=gpus[name])
        else:
            r.update(reference['evaluation']['models'][name])
    net,nominee=pick({k:summary['models'][k]['success'] for k in training},order)
    paired=comparisons(y,slots,methods=('ordinary',*order))
    for k,val in net.items():
        assert val==paired[k+'_minus_ordinary']['net']
    return dict(start=START,selection_only=True,tasks=list(TASKS),baseline=BASELINE,
                order=list(order),training={k:compact(r) for k,r in training.items()},
                reports=source,evaluation=summary,paired=paired,net=net,nomination=nominee)


def study(root):
    out=compare(root,53,SLATE,GPUS,CODE,check_training)
    out['schedule']={k:dict(period=p,quota=q) for k,(p,q) in CONFIG.items()}
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))
