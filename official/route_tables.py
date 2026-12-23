"""Old development tables reserved here for gate calibration. Never change the five test tables."""
import json
from pathlib import Path
import sys

import torch

from five_banks import BANKS,EVAL,OFFICIAL,locate
from fixed_five import STAMP,TASKS
from catalog_suite import ARMS,METHODS,source
from pool_catalog import identities
from pool_publish import BANK,CLASSIFIER
from refresh_fit import signature
from search_scoring import expected
from search_trial import SAFETY
from state_risk import digest,load

VALID={
    2458000:'e8118278a61e49fcf8fa75fb9b4246d5c19ee608f17ea8362e3695581c5fd78b',
    2458100:'211352730705dc8289dc208af95ad8d578b0b49e6d1d3ec6a2123e460d956066',
    2458200:'a886f71b84e2bc67eaf7129446e3718644dea0013930a03d5b3961cb6c662d05',
    2458300:'0b60ece9d641c6e9be5611c5cebbb1cd58b74e263e79e258202749430765ad79',
}
DEV=tuple(VALID)[:2]
CONFIRM=tuple(VALID)[2:]
TEST=tuple(BANKS)
RATES=(.005,.02,.10,.35,.70,.95)


def table(root,seed):
    if seed in VALID:
        p=root/'search45'/'wave8'/str(seed)/'bank.pt'
        sha=VALID[seed]
    else:
        p=root/'fiveBanks'/str(seed)/'bank.pt'
        sha=BANKS[seed]
    assert digest(p)==sha
    return p


def classifier(root):
    p=root/'rollouts'/'StableEqual20.pt'
    assert digest(p)==SAFETY and signature(load(p)['model'])==CLASSIFIER
    return p


def streams(seed):
    return set(range(seed,seed+8))|set(range(seed+50000,seed+50008))


def validate(root):
    p=classifier(root)
    s=load(p)['summary']
    shared=root/'target20'/'pool62'/'shared.pt'
    assert digest(shared)==BANK
    train=load(shared)
    avoid=identities(train)
    assert len(avoid)==262144
    used=set()
    assert len(s['banks'])==22
    for row,sha in zip(s['records'],s['banks'],strict=True):
        k=root/'rollouts'/row['folder']/'bank.pt'
        assert digest(k)==sha
        avoid.update(identities(load(k)))
        used.update(row['seeds'])
        used.update(i+50000 for i in row['seeds'])
    for seed in TEST:
        avoid.update(identities(load(table(root,seed))))
        used.update(streams(seed))
    rows=[]
    for seed,sha in VALID.items():
        assert used.isdisjoint(streams(seed))
        used.update(streams(seed))
        bank=load(table(root,seed))
        assert list(TASKS)==bank['info']['tasks'] and len(bank['info']['tags'])==7
        current=identities(bank)
        assert len(current)==8192 and current.isdisjoint(avoid)
        avoid.update(current)
        x=torch.tensor([expected(bank['cells'].long(),seed+i) for i in range(8)])
        tasks=torch.arange(5).repeat_interleave(512)
        assert torch.equal(bank['cells'][x]%5,tasks.expand_as(x))
        count=[int(v.unique().numel()) for v in x.T.split(512)]
        rows.append(dict(seed=seed,sha=sha,unique=count,overlap=0,episodes=x.numel()))
    _,sha,log=locate('original','official')
    assert sha==OFFICIAL
    assert digest(Path(__file__).with_name('evaluate.py'))==EVAL
    return dict(old=sha,log=log,classifier=SAFETY,score=CLASSIFIER,trained_on=s['sha'],
                tables=rows,train=BANK,excluded_risk_tables=s['banks'],test=STAMP,
                tasks=list(TASKS),screen=list(DEV),confirm=list(CONFIRM),rates=list(RATES),
                used_states=sum(sum(x['unique']) for x in rows))


def policies(root,name):
    assert name=='poolplain55' or name in [m+'59' for m in (*ARMS,*METHODS)]
    a,old,record=locate('original','official')
    b,proof=source(root,name)
    assert digest(a)==OFFICIAL==old==proof['parent']
    assert digest(b)==proof['sha']!=old
    return a,b,dict(old=old,old_log=record,new=proof['sha'],new_log=proof['log'],key=name)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(validate(Path(sys.argv[1])),indent=2,allow_nan=False))
