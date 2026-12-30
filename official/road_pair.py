"""Exploratory matched 0.6 endpoints for the five restart methods evaluated at 92k and 100k."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import torch
from apex_panel import inspect, CODES, NAMES, ENDS
from fixed_five import TASKS, verify
from nine_data import flags, digest, read_age, HERE
from replica_metric import check_slots
from seven_stats import draw_by_task
from probe_stats import intervals

assert CODES == ('MR','CR','DR','F','A')
SEED=1179210
N=102400


def classes(y):
    assert y.dtype.kind in 'iu' and np.isin(y,np.arange(6)).all()
    return np.stack((y==0,(y>=1)&(y<=3),y==5),-1).astype(np.int8)


def changes(x):
    assert x.shape[-2:]==(5,3)
    out={m+'_'+s:x[...,i,j] for i,m in enumerate(CODES)
         for j,s in enumerate(('success','force','timeout'))}
    for i,j in combinations(range(len(CODES)),2):
        out[CODES[j]+'_'+CODES[i]]=x[...,j,0]-x[...,i,0]
    assert len(out)==25
    return out


def matrices(before,after):
    assert before.shape==after.shape and before.ndim==3 and before.shape[:2]==(5,5)
    cells=6*before.astype(np.int64)+after
    matrix=np.stack([np.bincount(x.ravel(),minlength=36).reshape(6,6) for x in cells.transpose(1,0,2)])
    for a,b in [(before,2),(after,1)]:
        target=np.stack([(a==k).sum((0,2)) for k in range(6)],1)
        np.testing.assert_array_equal(matrix.sum(b),target)
    counts=matrix.sum(0)
    saved=int(counts[1:,0].sum())
    lost=int(counts[0,1:].sum())
    both=int(counts[1:,1:].sum())
    return dict(by_task=matrix.tolist(),transitions=counts.tolist(),saved=saved,lost=lost,both=both,
                first=saved+both,last=lost+both,net=saved-lost)


def analyze(before,after,slots,reps=5000):
    assert before.shape==after.shape==(*slots.shape,5)
    x=classes(after)-classes(before)
    slopes=x.mean((0,1,2))*100
    pts=changes(slopes)
    dr=draw_by_task(x.reshape(*slots.shape,15),slots,reps,SEED).mean(0).reshape(reps,5,3)
    result=intervals(pts,changes(dr),tuple(pts))
    data={m:matrices(before[...,i],after[...,i]) for i,m in enumerate(CODES)}
    for m,v in data.items():
        assert abs(pts[m+'_success']-100*v['net']/slots.size)<1e-10
    return dict(**result,codes=CODES,tasks=TASKS,classes=ENDS,scale=.6,seed=SEED,draws=reps,
                trials=slots.size,slots=sum(len(np.unique(s)) for bank in slots for s in bank),data=data)


def keys(d):
    assert d['scale']==.6 and d['trials']==N and d['slots']==37530
    assert len(d['records'])==5
    return [{k:r[k] for k in ('seed','bank','initial','slots')} for r in d['records']]


def check_early(root):
    torch.set_num_threads(2)
    src=Path('apexScaleCheck97.json')
    d=inspect(root)
    assert digest(src)==digest(HERE/src) and json.loads(json.dumps(d,allow_nan=False))==json.loads(src.read_bytes())
    verify(d)
    assert tuple(d['codes'])==CODES and tuple(d['order'])==NAMES and d['at']==92000
    panels=[]
    for m,label in zip(CODES,NAMES,strict=True):
        assert all(r['logs'][label]['gpu']==1 and r['models'][label]['sha']==d['totals'][label]['sha']
                   for r in d['records'])
        y=np.stack([flags(root,r,label) for r in d['records']])
        actual=np.stack([(y==k).sum((0,2)) for k in range(6)])
        np.testing.assert_array_equal(actual,d['reasons']['counts'][m])
        assert int(actual[0].sum())==d['totals'][label]['success']
        panels.append(y)
    return d,np.stack(panels,-1),{src.name:digest(src)}


def run(root):
    d,x,files=check_early(root)
    late,slots,models,sha=read_age(root,100,True)
    check_slots(slots)
    assert set(sha)=={'sevenScaleCheck97.json','farScaleCheck105.json'}
    for name,h in sha.items():
        f=Path(name)
        assert digest(f)==h and keys(d)==keys(json.loads(f.read_bytes()))
    after=np.stack([late[m] for m in CODES],-1)
    assert x.shape==after.shape==(5,5,4096,5)
    model={m:[d['totals'][label]['sha'],models[m][1]] for m,label in zip(CODES,NAMES,strict=True)}
    assert len(set(sum(model.values(),[])))==10
    result=analyze(x,after,slots)
    assert result['slots']==37530 and result['trials']==N
    return dict(**result,files={**files,**sha},models=model,ages=[92000,100000])


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,sort_keys=True,indent=2))
