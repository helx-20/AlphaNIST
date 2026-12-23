"""Fixed-suite launch checks for the two 54k policies using one shared start pool."""
import json
from pathlib import Path
import sys

import torch

from five_banks import BANKS,BASE
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from joint_compare import verified
from state_risk import digest


ARMS=('poolplain','pooltree')


def training(folder,key):
    i=ARMS.index(key)
    pair=folder/'poolPair1000.json'
    data=json.loads(pair.read_bytes())
    assert data['updates']==1000 and data['steps']==262144000 and len(data['shared_uniforms'])==2
    tag='Search'+key.capitalize()+'S66U1000'
    proof=folder/(tag+'.json')
    log=folder/(tag+'.log')
    assert digest(proof)==data['records'][i]
    d=json.loads(proof.read_bytes())
    assert d['stem']==tag and d['log']==digest(log) and d['solver_faults']==0
    assert d['arm']==('control','tree')[i] and d['entropy']==.006 and d['updates']==1000
    assert d['total']==data[d['arm']] and d['total']['steps']==data['steps']
    assert d['reference']==data['reference'] and d['start']==BASE
    assert [r['seed'] for r in d['ranks']]==[66,67]
    assert all((r['branches'] is None)==(i==0) for r in d['ranks'])
    return verified(log,54000),d['model']['sha'],d['log']


def locate(key):
    files=training(Path('.'),key)
    assert digest(files[0])==files[1]
    return files


def job(root,machine,key,seed):
    assert machine=='eight' and seed in BANKS and key in ARMS
    out=root/'fiveBanks'/str(seed)
    assert digest(out/'bank.pt')==BANKS[seed]
    assert not any((out/(key+s)).exists() for s in ('.json','-summary.json'))
    return out,*locate(key),BANKS[seed]


def run(root):
    sources={k:locate(k) for k in ARMS}
    rows=[]
    for seed,sha in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==sha
        rec,_,_=audit(folder,seed,{k:(k,z[0]) for k,z in sources.items()})
        rec['logs']={k:five_log('eight',k,seed,rec['models'][k],z[0],z[2],folder) for k,z in sources.items()}
        rows.append(rec)
    result=dict(machine='eight',order=list(ARMS),tasks=list(TASKS),trials=102400,slots=37530,records=rows,
                training={k:dict(sha=a[1],log=a[2]) for k,a in sources.items()},
                pair=digest(Path('poolPair1000.json')),manifest=STAMP,totals=summary(rows,ARMS))
    verify(result)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==2
        print(json.dumps(run(root),allow_nan=False,indent=2))
