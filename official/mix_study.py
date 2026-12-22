"""Screen four joint reset laws while retaining equal target task probabilities."""
import json
from pathlib import Path
import sys

from joint_reset import JOINT
from parallel_report import compact,provenance,signature
from search_trial import Trial,START
from state_risk import digest
from tune_study import compare,pick

CODE='bcf0f28417759b2c7ff25cf47bbc906c73d8eb80'
CONFIG={'jointcost':(.5,False),'jointsoft':(.25,False),'jointfail':(0.,False),'bytask':(0.,True)}
SLATE=tuple(CONFIG)
GPUS=dict(jointcost=0,jointsoft=2,jointfail=4,bytask=6)
SEEDS=[106,108]
BANKS=[2460000,2460100,2460200,2460300]
PILOT='50d8049054a257b0ce4ce0a231ef2a9bcc4dee36e382d82da0c7122c142c6c65'


def nominate(counts):
    return pick(counts,SLATE)


def check_training(folder,t):
    assert t.name in CONFIG
    r=json.loads((folder/(t.stem+'.json')).read_text())
    path=folder/(t.stem+'.log')
    assert r['log']==digest(path)
    assert r['stem']==t.stem and r['name']==t.name and r['updates']==t.updates
    assert [i['seed'] for i in r['ranks']]==list(t.seeds)
    assert r['entropy']==t.entropy==0 and r['start']==START
    assert (r['proposal_mix'],r['half_life_updates'])==(.5,300)
    assert r['joint_normalization'] is True
    assert (r['cost_exponent'],r['task_only'])==CONFIG[t.name]==JOINT[t.name]
    if t.first==66:
        provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=CODE)
    else:
        assert t.first==966 and t.updates==128
    bound=2.
    for row in r['ranks']:
        h=row['history']
        assert [z['first'] for z in h]==[0,*range(1950,32*t.updates+2,1600)]
        assert all(abs(x-.2)<1.e-12 for x in h[0]['task_mass'])
        assert all(min(z['task_mass'])>=.1-1e-12 and abs(sum(z['task_mass'])-1)<1.e-12 for z in h)
        assert all(max(z['task_mass'])>.2 for z in h[1:])
        assert all(len(z[k])==5 and min(z[k])>=0 for z in h for k in ('weighted_steps','weighted_draws'))
        assert sum(z['starts'] for z in h)==row['draws']
        assert h[0]['max_ratio']==h[0]['min_ratio']==1
        assert all(0<z['min_ratio']<1<z['max_ratio']<=bound+1e-12 for z in h[1:])
    assert compact(r)['prefix_events']==0
    return r


def traffic(r):
    rows=[z for a in r['ranks'] for z in a['history']]
    def share(v):
        return [x/sum(v) for x in v]
    summaries={key:share(list(map(sum,zip(*(x[key] for x in rows),strict=True))))
               for key in ('draws','weighted_draws','weighted_steps')}
    steps=[b[0] for b in r['by_task']]
    assert len(steps)==5 and sum(steps)==r['total']['steps']
    return dict(summaries,steps=share(steps))


def engineering(folder):
    """Pilot runs use only the first host. Confirmation pairs share the second host."""
    t=Trial('history',966,128)
    f=folder/(t.stem+'.json')
    assert digest(f)==PILOT
    ref=json.loads(f.read_text())
    assert ref['log']==digest(folder/(t.stem+'.log'))
    table={'history':compact(ref)}
    for m in SLATE:
        r=check_training(folder,Trial(m,966,128))
        assert signature(r)==signature(ref)
        assert all(r[k]==ref[k] for k in ('start','updates','initial_lr','entropy','solver_faults'))
        assert r['total']['steps']==ref['total']['steps']
        table[m]=dict(compact(r),traffic=traffic(r))
    return table


def study(root):
    out=compare(root,58,SLATE,GPUS,CODE,check_training)
    out['settings']={k:dict(proposal_mix=.5,half_life_updates=300,cost_exponent=c,task_only=p)
                     for k,(c,p) in CONFIG.items()}
    out['traffic']={m:traffic(check_training(Path('.'),Trial(m,66,1000))) for m in SLATE}
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))
