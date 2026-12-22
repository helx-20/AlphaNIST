"""Compare four ways to count past failures for reset proposals."""
import json
from pathlib import Path
import sys

from cause_tilt import TILTS
from parallel_report import compact,provenance,signature
from search_trial import Trial,START
from state_risk import digest
from tune_study import compare,pick

CODE='bd0828b2b0e9b311d5621b33e8a8b1c44bd677ad'
CONFIG={'hazards':(1.,1.,0.),'delays':(0.,0.,1.),'afterfive':(0.,1.,1.),'latehazard':(0.,1.,0.)}
SLATE=tuple(CONFIG)
GPUS=dict(hazards=0,delays=2,afterfive=4,latehazard=6)
SEEDS=[114,116]
BANKS=[2462000,2462100,2462200,2462300]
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
    assert tuple(r['cause_multipliers'])==CONFIG[t.name]==TILTS[t.name]
    if t.first==66:
        provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=CODE)
    else:
        assert t.first==966 and t.updates==128
    bound=2.
    for row in r['ranks']:
        h=row['history']
        assert [z['first'] for z in h]==[0,*range(1950,32*t.updates+2,1600)]
        assert all(sum(z['draws'])==z['starts'] for z in h)
        assert sum(z['starts'] for z in h)==row['draws']
        assert h[0]['max_ratio']==h[0]['min_ratio']==1
        assert all(0<z['min_ratio']<1<z['max_ratio']<=bound+1e-12 for z in h[1:])
    assert compact(r)['prefix_events']==0
    return r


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
        table[m]=compact(r)
    return table


def study(root):
    out=compare(root,60,SLATE,GPUS,CODE,check_training)
    out['settings']={m:dict(proposal_mix=.5,half_life_updates=300,cause_multipliers=w)
                     for m,w in CONFIG.items()}
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))
