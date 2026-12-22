"""Four single-parameter changes to delayed failure-driven reset sampling."""
import json
from pathlib import Path
import sys

from online_starts import MEMORY
from parallel_report import compact,provenance,signature
from search_trial import Trial,START
from state_risk import digest
from tune_study import compare,pick

CODE='9fe5345f8951324f7f563d74e0438916c9460991'
CONFIG={'mild':(.25,300),'strong':(.75,300),'recent':(.5,100),'long':(.5,900)}
SLATE=tuple(CONFIG)
GPUS=dict(mild=0,strong=2,recent=4,long=6)
SEEDS=[90,92]
BANKS=[2456000,2456100,2456200,2456300]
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
    config=(r['proposal_mix'],r['half_life_updates'])
    assert config==CONFIG[t.name]==MEMORY[t.name]
    if t.first==66:
        provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=CODE)
    else:
        assert t.first==966 and t.updates==128
    bound=1/(1-config[0])
    for row in r['ranks']:
        h=row['history']
        assert [z['first'] for z in h]==[0,*range(1950,32*t.updates+2,1600)]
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
    out=compare(root,54,SLATE,GPUS,CODE,check_training)
    out['settings']={k:dict(proposal_mix=m,half_life_updates=h) for k,(m,h) in CONFIG.items()}
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))
