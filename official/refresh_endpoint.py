"""Primary 59k endpoint with paired errors and slot support on the fixed suite."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import estimate
from five_development import run as five,plan
from fixed_five import SEEDS,STAMP,TASKS,verify
from long_panel import indicators,read_lanes
from refresh_training import NAMES
from slowdown import transition
from state_risk import digest


def support(a,b,slots):
    """Count net gains and losses after grouping repeats within bank and task."""
    assert a.shape==b.shape==slots.shape and a.ndim==3
    assert np.isin(a,[0,1,2]).all() and np.isin(b,[0,1,2]).all()
    delta=(b==0).astype(int)-(a==0).astype(int)
    sums=[]
    overlap=0
    for bank,index in zip(delta,slots,strict=True):
        for diff,ids in zip(bank,index,strict=True):
            _,inv=np.unique(ids,return_inverse=True)
            d=np.bincount(inv,weights=diff)
            sums.append(d)
            overlap+=len(set(ids[diff>0])&set(ids[diff<0]))
    n=np.concatenate(sums)
    assert n.sum()==delta.sum() and np.all(n==np.rint(n))
    return dict(total=len(n),improved=int((n>0).sum()),worse=int((n<0).sum()),equal=int((n==0).sum()),
                both_directions=overlap,net=int(n.sum()))


def compare(panel,slots,ref,arm,reps=5000):
    assert ref!=arm
    left,t=panel[ref]
    right,u=panel[arm]
    x=indicators(left,t)
    y=indicators(right,u)
    metrics=('clean','safety','timeout','by100')
    data={m+'_'+k:v[k] for m,v in ((ref,x),(arm,y)) for k in metrics}
    pairs={k:{arm+'_'+k:1,ref+'_'+k:-1} for k in metrics}
    d=estimate(data,slots,pairs,reps=reps)
    assert all(sum(d[k]['by_task'][i] for k in metrics[:3])==0 for i in range(5))
    assert all(sum(d[k]['by_bank'][i] for k in metrics[:3])==0 for i in range(len(slots)))
    table=transition(left,right)
    q=support(left,right,slots)
    assert sum(table[0][1:])==d['clean']['lost'] and table[1][0]+table[2][0]==d['clean']['won']
    assert q['net']==d['clean']['net']
    assert q['improved']+q['worse']+q['equal']==q['total']
    by_task=[transition(left[:,i],right[:,i]) for i in range(5)]
    by_bank=[transition(a,b) for a,b in zip(left,right,strict=True)]
    assert np.array_equal(np.sum(by_task,axis=0),table) and np.array_equal(np.sum(by_bank,axis=0),table)
    return dict(reference=ref,candidate=arm,outcomes=d,transition=table,by_task=by_task,by_bank=by_bank,slots=q)


def reconcile(r,v,expected_slots=37530):
    q=r['outcomes']['clean']
    assert v['wins']==q['won'] and v['losses']==q['lost']
    for k in ('net','by_task','by_bank',*TASKS,'macro','other_four'):
        assert q[k]==v[k],k
    s=r['slots']
    assert s['net']==q['net'] and s['total']==expected_slots
    assert s['improved']+s['worse']+s['equal']==expected_slots
    assert s['both_directions']<=min(q['won'],q['lost'])


def run(root):
    p=Path('refreshFive59000.json')
    t=Path('refreshTraining54.json')
    v=json.loads(p.read_bytes())
    verify(v)
    assert v['wave']==59000 and (v['machine'],v['order'])==plan(59000)
    assert v==five(root,59000)
    train=json.loads(t.read_bytes())
    for k,name in NAMES.items():
        source=train['training'][k]
        model=k+'59'
        assert source['stem']==name and source['training']==digest(Path(name+'.json'))
        assert source['log']==v['training'][model]['log']
        point=source['intervals'][-1]
        assert point['end']==59000 and point['model']==v['totals'][model]['sha']
    assert train['training']['fresh']['start']==train['training']['fixed']['start']
    assert train['training']['fresh']['ranks']==train['training']['fixed']['ranks']
    panel,slots=read_lanes(root,[v])
    totals={}
    for m,(y,times) in panel.items():
        totals[m]={k:int(mask.sum()) for k,mask in indicators(y,times).items()}
        assert totals[m]['clean']==v['totals'][m]['success']
    pairs={}
    for ref,m in [('fixed59','fresh59'),('plain59','fresh59'),('plain59','fixed59')]:
        a=compare(panel,slots,ref,m)
        reconcile(a,v['vs_fixed' if ref=='fixed59' else 'contrasts'][m])
        pairs[m+'_minus_'+ref]=a
    return dict(manifest=STAMP,tasks=list(TASKS),banks=list(SEEDS),trials=slots.size,
                training=digest(t),evaluation=digest(p),totals=totals,
                classes=['clean','safety','timeout'],primary='fresh59_minus_fixed59',pairs=pairs)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
