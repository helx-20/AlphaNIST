"""Compare the two closed 65k policies to their closed 59k predecessors on paired slots."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from fixed_five import STAMP,TASKS,verify
from grow_progress import same
from grow_suite import METHODS,old,label,source,anchors,matched
from rank_sensitivity import draw
from replica_metric import check_slots
from state_risk import digest


def pairs():
    for name,age,previous in [('closed',65,59),('open',64,58),('last',65,64)]:
        for m in METHODS:
            before=old(m,previous) if previous<60 else label(m,previous*1000)
            yield name+'_'+m,age,label(m,age*1000),before


def intervals(matrix,slots,reps):
    assert matrix.shape==(*slots.shape,6)
    pp=matrix.mean((0,1,2))*100.
    samples=draw(matrix,slots,reps)
    error=np.abs(samples-pp)
    radius={str(k):float(np.percentile(error[:,:k].max(axis=1),95)) for k in (2,6)}
    assert radius['2']<=radius['6']+1.e-10
    return pp,np.percentile(samples,[2.5,97.5],axis=0).T,radius


def run(root,reps=5000):
    assert tuple(METHODS)==('growplain','growtree')
    inputs=anchors(root)
    sources={}
    for age in (64,65):
        for m in METHODS:
            name=label(m,age*1000)
            inputs[name]=source(root,name)
            assert inputs[name][1]['parent']==inputs[old(m,58)][1]['sha']
    truth,y,slots=matched(root,inputs,65000)
    check_slots(slots)
    refs={}
    for age in (64,65):
        f=Path(f'grow{age}.json')
        refs[age]=r=json.loads(f.read_bytes())
        assert r['at']==age*1000 and verify(r)==verify(truth)
        same(truth,r,r['order'])
        sources[f.name]=digest(f)
    assert truth['order']==refs[65]['order']
    changes=[]
    contrasts={}
    for name,age,a,b in pairs():
        row=refs[age]['pairs'][a+'_minus_'+b]
        assert row['candidate']==a and row['reference']==b
        qa,qb=y[a][0],y[b][0]
        diff=[]
        for i,k in enumerate(('clean','safety','timeout')):
            tmp=(qa==i).astype(np.int8)-(qb==i).astype(np.int8)
            outcome=row['outcomes'][k]
            assert tmp.sum((0,2)).tolist()==outcome['by_task'] and tmp.sum((1,2)).tolist()==outcome['by_bank']
            assert tmp.sum()==outcome['net'] and (tmp>0).sum()==outcome['won'] and (tmp<0).sum()==outcome['lost']
            diff.append(int(tmp.sum()))
            if i==0:
                changes.append(tmp)
        assert not sum(diff)
        v=row['outcomes']['clean']
        contrasts[name]=dict(after=a,before=b,won=v['won'],lost=v['lost'],net=v['net'],safety=diff[1],
                             timeout=diff[2],tasks=v['by_task'],banks=v['by_bank'],pp=v['macro']['pp'],
                             individual=v['macro']['interval'])
    x,ci,radius=intervals(np.stack(changes,axis=-1),slots,reps)
    for i,v in enumerate(contrasts.values()):
        assert abs(x[i]-v['pp'])<1.e-10
        if reps==5000:
            np.testing.assert_allclose(ci[i],v['individual'],rtol=0,atol=1.e-10)
        v['joint']={k:[v['pp']-r,v['pp']+r] for k,r in radius.items() if i<int(k)}
    return dict(steps=6000*2*4096*32,sources=sources,manifest=STAMP,slots=37530,trials=102400,
                tasks=list(TASKS),bootstrap=reps,counts={k:v['success'] for k,v in truth['totals'].items()},
                changes=contrasts,radius=radius)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
