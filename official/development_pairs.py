"""Cross-arm contrasts on exactly the same five banks and training seed.

Exploratory only. The intervals describe paired evaluation variation conditional
on the trained policies. They do not adjust for development or seed selection.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import SEEDS,STAMP,TASKS,verify
from five_development import plan
from five_replay import record,reconstruct
from search_scoring import batch,contrasts,expected
from state_risk import digest,load


BASIC={9:('bandtotal',),10:('bytask',)}
CROSS={**BASIC,22:('nested','halftask')}


def panels(root,waves):
    review=root/'transport50'/'review'
    runs={}
    hashes={}
    keep={'ordinary':9}
    for w,methods in waves.items():
        file=review/f'develop{w}'/f'develop{w}.json'
        r=json.loads(file.read_bytes())
        verify(r)
        assert r['wave']==w and (r['machine'],r['order'])==plan(w)
        assert r['machine']=='eight' and r['reference']=='ordinary'
        runs[w]=r
        hashes[w]=digest(file)
        for name in methods:
            assert name in r['order'] and name not in keep
            keep[name]=w
    assert 9 in runs
    base=runs[9]
    for run in runs.values():
        assert run['training']['ordinary']==base['training']['ordinary']
        assert [row['models']['ordinary'] for row in run['records']]==[row['models']['ordinary'] for row in base['records']]
    assert len({runs[w]['training'][m]['sha'] for m,w in keep.items()})==len(keep)
    records={m:[] for m in keep}
    slots=[]
    for b,seed in enumerate(SEEDS):
        p=root/'fiveBanks'/str(seed)/'bank.pt'
        assert digest(p)==base['records'][b]['bank']
        bank=load(p)
        cells=bank['cells'].long()
        ids=[expected(cells,seed+i) for i in range(8)]
        tags=(cells[torch.tensor(ids)]//5).tolist()
        slots.append(batch(ids))
        sign=None
        for m,w in keep.items():
            result=runs[w]
            dest,key=record(review,w,seed,m)
            row=result['records'][b]['models'][m]
            sha=result['training'][m]['sha']
            item,y,initial=reconstruct(dest,key,bank,seed,row['record'],sha,ids,tags)
            assert item==row and [x[0] for x in initial]==base['records'][b]['initial']
            if sign is None:
                sign=initial
            assert initial==sign
            records[m].append(y)
    ids=np.stack(slots)
    assert ids.shape==(5,5,4096)
    assert sum(len(np.unique(i)) for b in ids for i in b)==37530
    return {m:np.stack(rows) for m,rows in records.items()},ids,hashes


def estimate(values,ids,formula,reps=5000):
    assert all(v.shape==ids.shape and np.isin(v,[0,1]).all() for v in values.values())
    changes={}
    scale={}
    for label,terms in formula.items():
        assert len(terms)>1 and sum(terms.values())==0
        assert all(type(c) is int and c!=0 for c in terms.values())
        scale[label]=sum(n for n in terms.values() if n>0)
        changes[label]=sum(c*values[m].astype(np.int64) for m,c in terms.items())
    # Divide the interaction by two for the bounded-difference bootstrap,
    # then restore its units on both the estimate and interval endpoints.
    z=np.stack([x/scale[name] for name,x in changes.items()],axis=-1)
    out=contrasts(z,ids,list(formula),reps=reps)
    for name,d in changes.items():
        a=scale[name]
        row=out[name]
        for k in (*TASKS,'macro','other_four'):
            r=row[k]
            r['pp']*=a
            r['interval']=[v*a for v in r['interval']]
        assert abs(row['macro']['pp']-d.mean()*100.)<1.e-10
        row.update(coefficients=formula[name],by_bank=d.sum((1,2)).tolist(),
                   by_task=d.sum((0,2)).tolist(),net=int(d.sum()))
        if a==1:
            row.update(won=int((d>0).sum()),lost=int((d<0).sum()))
    return out


def specification(nested):
    pairs=[('bandtotal','bytask')]
    if nested:
        pairs.extend((m,n) for m in ('nested','halftask') for n in ('bandtotal','bytask','ordinary'))
        pairs.append(('halftask','nested'))
    result={m+'_minus_'+n:{m:1,n:-1} for m,n in pairs}
    if nested:
        result['interaction']=dict(nested=1,bandtotal=-1,bytask=-1,ordinary=1)
    return result


def run(root,nested):
    rows,ids,hashes=panels(root,CROSS if nested else BASIC)
    return dict(exploratory=True,inputs=hashes,manifest=STAMP,tasks=list(TASKS),
                trials=int(ids.size),success={m:int(v.sum()) for m,v in rows.items()},
                contrasts=estimate(rows,ids,specification(nested)))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('basic','nested')
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='nested'),indent=2,allow_nan=False))
