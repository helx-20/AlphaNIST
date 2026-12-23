"""Rank predeclared single policies at 59k. Routing, old starts and intermediate results are ineligible."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_five import STAMP, TASKS, SEEDS, verify
from five_banks import OFFICIAL
from replica_build import FAMILIES, PINS, SEED_PAIRS, SMOKE

CONTROL='flatplain'
ORDER=('poolplain','pooltree','flowplain','flowtree','histplain','histtree','histlight')
assert ORDER+(CONTROL,)==tuple(m for group in FAMILIES.values() for m in group)
METHODS=ORDER+(CONTROL,'adaptive')


def family(name):
    value,=[k for k,v in FAMILIES.items() if name in v]
    return value


def rank(scores):
    assert set(scores)==set(METHODS)
    assert all(type(v) is int and 0<=v<=102400 for v in scores.values())
    return max(ORDER,key=scores.__getitem__)


def freeze(report):
    verify(report)
    assert report['machine']=='original' and report['at']==59000 and report['parent']==OFFICIAL
    assert set(report['totals'])==set(report['training'])=={m+'59' for m in METHODS}
    models={}
    scores={}
    for m in METHODS:
        k=m+'59'
        r=report['training'][k]
        a=report['totals'][k]
        assert r['age']==59000 and r['parent']==OFFICIAL and a['sha']==r['sha']!=OFFICIAL
        if m!='adaptive':
            assert (r['entropy_on'],r['entropy_off'])==(4000,1000)
        models[m]=dict(sha=r['sha'],log=r['log'],by_task=a['by_task'])
        scores[m]=sum(a['by_task'])
    assert scores['adaptive']==100834
    selected=rank(scores)
    data=dict(order=list(ORDER),selected=selected,control=CONTROL,source=report['previous'],
              endpoint=59000,parent=OFFICIAL,manifest=STAMP,tasks=list(TASKS),tables=list(SEEDS),
              official54=100823,official59=scores['adaptive'],models=models,scores=scores,
              screening=[66,67],replications=[list(v) for v in SEED_PAIRS],pins=PINS,
              selected_family=family(selected),margin=scores[selected]-scores[CONTROL])
    check(data)
    return data


def check(data):
    assert data['order']==list(ORDER) and data['control']==CONTROL and data['pins']==PINS
    assert data['replications']==[list(v) for v in SEED_PAIRS] and data['screening']==[66,67]
    assert data['endpoint']==59000 and data['parent']==OFFICIAL and data['manifest']==STAMP
    assert data['tasks']==list(TASKS) and data['tables']==list(SEEDS)
    assert data['official54']==100823 and data['official59']==100834==data['scores']['adaptive']
    winner=rank(data['scores'])
    assert data['selected']==winner and data['selected_family']==family(winner)
    assert data['margin']==data['scores'][winner]-data['scores'][CONTROL]
    models=data['models']
    assert set(models)==set(METHODS) and len({v['sha'] for v in models.values()})==len(METHODS)
    for k,v in models.items():
        assert len(v['by_task'])==5 and all(type(c) is int and 0<=c<=20480 for c in v['by_task'])
        assert sum(v['by_task'])==data['scores'][k]
        for d in (v['sha'],v['log'],data['source']):
            assert len(d)==64 and len(bytes.fromhex(d))==32
    return winner


def authorize(path,digest,method,seed,budget,gate=None):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==digest
    winner=check(json.loads(raw))
    assert method in (winner,CONTROL)
    assert (seed,budget)==(SMOKE,36) or (budget==5000 and seed in sum(SEED_PAIRS,()))
    if seed in SEED_PAIRS[1]:
        assert gate
        from replica_metric import first_pass
        assert first_pass(path.with_name('replicaRound1.json'),gate,digest,winner,SEED_PAIRS[0])
    else:
        assert gate in (None,'first')
    return family(method)


def lock(root):
    import torch
    from catalog_suite import study
    torch.set_num_threads(2)
    report,panel,_=study(root,59000)
    data=freeze(report)
    assert int((panel['adaptive54'][0]==0).sum())==data['official54']
    for method in METHODS:
        assert (panel[method][0]==0).sum((0,2)).tolist()==data['models'][method]['by_task']
    return data


if __name__=='__main__':
    if len(sys.argv) in (7,8):
        _,mode,path,proof,name,s,n,*after=sys.argv
        assert mode=='authorize'
        print(authorize(Path(path),proof,name,int(s),int(n),*after))
    else:
        assert len(sys.argv)==2
        print(json.dumps(lock(Path(sys.argv[1])),indent=2,allow_nan=False))
