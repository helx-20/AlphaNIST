"""Post hoc partition of clean success differences at the original action noise."""
import json,sys
from pathlib import Path
import numpy as np
from fixed_five import TASKS,verify
from search_scoring import batch
from slowdown import outcomes
from replica_metric import check_slots
from dense_stage_note import read
from return_compare import CODES,AGES,SEED,draw_by_task,digest
from probe_stats import intervals

LABELS=('success','safety_1_8','safety_9_32','safety_33_375','timeout')
FIELDS=(*LABELS[1:],'old','new')
PAIRS=('PR_P','MR_M','DR_D')
assert CODES==('P','M','D','PR','MR','DR') and tuple(AGES)==(85,86,87,88)


def classify(y,t):
    assert y.shape==t.shape and np.isin(y,[0,1,2]).all()
    assert (t>=1).all() and (t<=375).all() and (t[y==2]==375).all()
    z=np.where(y==1,1+(t>8).astype(int)+(t>32).astype(int),y*2)
    assert np.array_equal(z==0,y==0)
    return z.astype(np.int8)


def files(root,report,key):
    index=[]
    z=[]
    for rec in report['records']:
        p=root/'fiveBanks'/str(rec['seed'])/(key+'.json')
        proof=rec['models'][key]
        d=read(p,proof['record'])
        assert d['horizon_steps']==375 and d['quick_per_task']==4096 and d['bank']==rec['bank']
        rows=d['trials']
        for i,r in enumerate(rows):
            assert r['lane']==list(range(2560)) and r['seed']==rec['seed']+i
            assert r['factor']==.9 and r['sha']==proof['sha'] and r['excluded']==0
            assert r['initial']==rec['initial'][i]
            assert r['task']==[r['names'].index(task) for task in TASKS for _ in range(512)]
        t=np.asarray([r['length'] for r in rows])
        y,_=outcomes(np.asarray([r['outcome'] for r in rows]),t)
        for i,k in enumerate(('by_task','safety','timeout')):
            assert (batch(y)==i).sum(1).tolist()==proof[k]
        z.append(batch(classify(y,t)))
        index.append(batch([r['slots'] for r in rows]))
    return np.stack(z),np.stack(index)


def table(a,b,baseline):
    # Positive signs always favour the restart method (a).
    v=[(b==i).astype(np.int8)-(a==i) for i in range(1,5)]
    inc=(a==0).astype(np.int8)-(b==0)
    assert np.array_equal(sum(v),inc)
    v.extend((inc*(baseline!=0),inc*(baseline==0)))
    assert np.array_equal(v[-2]+v[-1],inc)
    return np.stack(v,-1)


def inspect(y,base,slots,reps=5000):
    assert y.shape==(*slots.shape,4,6) and base.shape==slots.shape
    assert np.isin(y,np.arange(5)).all() and np.isin(base,np.arange(5)).all()
    counts=np.stack([(y==i).sum((0,2)) for i in range(5)])
    start=np.stack([(base==i).sum((0,2)) for i in range(5)])
    assert (counts.sum(0)==slots.size//5).all() and (start.sum(0)==slots.size//5).all()
    inc=np.stack([table(y[...,j+3],y[...,j],base[...,None]) for j in range(3)],-2)
    assert inc.shape==(*slots.shape,4,3,6)
    tasks=inc.sum((0,2))
    point=tasks.sum((0,1))*100/(slots.size*4)
    draws=draw_by_task(inc.reshape(*slots.shape,-1),slots,reps).mean(0).reshape(reps,4,3,6).mean(1)
    def cols(x):
        return {p+'_'+f:x[...,i,j] for i,p in enumerate(PAIRS) for j,f in enumerate(FIELDS)}
    result=intervals(cols(point),cols(draws),tuple(cols(point)))
    return dict(**result,codes=CODES,ages=AGES,tasks=TASKS,pairs=PAIRS,fields=FIELDS,labels=LABELS,
                counts=counts.tolist(),start=start.tolist(),by_task=tasks.tolist(),
                seed=SEED,reps=reps,trials=slots.size,slots=sum(len(np.unique(t)) for b in slots for t in b))


def run(root):
    src=Path('returnFull88.json')
    full=read(src)
    assert full['family']==25 and full['trials']==102400 and full['seed']==SEED
    got=[]
    base=None
    for a in AGES:
        p=Path(f'returnPoint{a}.json')
        r=read(p,full['inputs'][p.name])
        verify(r)
        assert r['at']==a*1000 and r['order'][0]=='s84plain84'
        rows=[]
        for k in r['order']:
            arr,index=files(root,r,k)
            if base is None:
                base,slots=arr,index
                check_slots(slots)
                assert (base==0).sum()==101378
            assert np.array_equal(slots,index)
            rows.append(arr)
        assert np.array_equal(base,rows[0])
        got.append(np.stack(rows[1:],-1))
    ans=inspect(np.stack(got,-2),base,slots)
    for tag in PAIRS:
        values=[ans['items'][tag+'_'+c]['pp'] for c in FIELDS]
        for j in (values[:4],values[4:]):
            assert abs(sum(j)-full['items'][tag+'_mean']['pp'])<1e-10
    return dict(**ans,source=digest(src),inputs=full['inputs'])


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
