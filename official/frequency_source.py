"""Resolve only the four-refresh continuation, separate from the two-refresh comparison."""
from pathlib import Path
import sys

from five_banks import BANKS
from frequent_review import TRAIN
from more_plan import PARENTS
from state_risk import digest


def name_at(age):
    assert age in range(65000,69001,1000)
    return f'freq{age//1000}'


def check(meta,name,age):
    assert name==name_at(age) and meta['age']==age
    assert meta['method']=='growplain' and meta['arm']=='control'
    assert meta['stem']=='SearchFrequentplainS70U5000' and not meta['solver_faults']
    assert meta['parent']==PARENTS['growplain']['actor'] and meta['code']==TRAIN
    assert meta['ticks']==(age-64000)*32
    assert meta['entropy_on']==min(age,68000)-64000 and meta['entropy_off']==max(0,age-68000)
    assert [v['at'] for v in meta['changes']]==list(range(32000,min(128000,meta['ticks'])+1,32000))


def source(root,name):
    # Put the audit folder from frequent_review.py on PYTHONPATH.
    from frequent_transfer import lookup
    age=int(name[-2:])*1000
    assert name_at(age)==name
    path,v=lookup(root,'growplain',age)
    check(v,name,age)
    assert path.name==f'model_{age}.pt' and path.parent.parent.parent.name=='freq68'
    assert digest(path)==v['model']['sha']
    return path,dict(sha=v['model']['sha'],release=digest(path.parent/'record.json'),
                     **{k:v[k] for k in ('age','parent','log','first','pilot','lr','entropy_on','entropy_off',
                                           'changes','training','initial')})


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,v=source(root,name)
    return folder,path,v['sha'],v['log'],BANKS[seed]


if __name__=='__main__':
    assert len(sys.argv)==5
    print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
