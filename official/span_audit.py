"""Verify every checkpoint, entropy coefficient, initialization and the two adaptive catalogs."""
import json
from pathlib import Path
import sys

import torch

from five_banks import BANKS
from span_restore import BASE,SEEDS,report,stem
from span_state import PILOT,confirm_model,trace,cut,rows
from state_risk import load,digest,check_disjoint


def audit(root,n):
    name=stem(n)
    log=Path(name+'.log')
    raw=log.read_bytes()
    lines=raw.decode().splitlines()
    assert sorted(rows(lines,'LONG_DONE'))==[f'{s} {n}' for s in SEEDS]
    assert len(rows(lines,'LONG_STEP'))==n*2
    assert not any(x.startswith(('Traceback','RuntimeError','AssertionError','SOLVER_FAULT')) for x in lines)
    final=trace(cut(raw,BASE+n),BASE+n)
    a,b=[Path(x.split()[0]) for x in rows(lines,'CONTINUE')]
    assert a==b==root/'adaptive67'/'adaptiveParent_five_4096_0'/'model_59000.pt'
    assert report(a,a.with_name('AdaptiveS68U5000.json'))['sha']==final['parent']
    prev=None
    for s,x in zip(SEEDS,final['first'],strict=True):
        path=root/'adaptive67'/name/f'catalog-{s}.pt'
        assert digest(path)==x['bank']
        bank=load(path)
        assert torch.bincount(bank['cells'].long()%5,minlength=5).tolist()==x['catalog']
        for key,stamp in BANKS.items():
            ref=root/'fiveBanks'/str(key)/'bank.pt'
            assert digest(ref)==stamp
            check_disjoint(bank,load(ref))
        if prev is not None:
            check_disjoint(bank,prev)
        prev=bank
    rate={int(u):float(end) for s,u,coef,begin,end in map(str.split,rows(lines,'LONG_STEP')) if int(s)==SEEDS[0]}
    chosen=([n] if n==PILOT else list(range(200,n+1,200)))
    sealed=rows(lines,'VERIFIED')
    assert len(sealed)==len(chosen)==len(rows(lines,'STAGED'))
    points=[]
    for i,r in zip(chosen,sealed,strict=True):
        f,tick,stop=r.split()
        p=Path(f)
        assert str(p)==f and p.parent.parts[-5:-1]==(name,'logs','rsl_rl','nist')
        assert int(tick)==i*32 and int(tick)<=int(stop)<=int(tick)+352
        assert rows(lines,'STAGED').count(f'{p} {tick}')==1
        points.append(dict(age=BASE+i,**confirm_model(p,BASE+i,rate[i])))
    if n!=PILOT:
        trial=Path(stem(PILOT)+'.json')
        doc=json.loads(trial.read_bytes())
        assert doc['log']==digest(trial.with_suffix('.log')) and doc['code']==final['code']
        assert doc['parent']==final['parent'] and doc['age']==BASE+PILOT
        final['pilot']=digest(trial)
        final['repeated_start']=[{k:u[k]==v[k] for k in ('bank','slots','age','first','catalog')}
                                 for u,v in zip(doc['first'],final['first'],strict=True)]
    final.update(prefix=final['log'],log=digest(log),checkpoints=points)
    return final


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(audit(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
