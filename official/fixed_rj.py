"""One previously named task check. Do not use to select or adjust any training run."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
from fixed_stats import SEED,REPS,SIZES,grouped,draw,family
from fixed_five import TASKS,verify
from fixed_panel import AGES,collect,PLAIN,FORK,paired,label
from stream_note import match
from replica_metric import check_slots

OUTCOMES=('clean','safety','timeout')

def assess(pp,samples):
    assert np.isfinite(samples).all() and np.isfinite(pp)
    sd=float(samples.std(ddof=1))
    interval=None
    direction='undefined'
    if sd>1.e-11:
        interval=np.quantile(samples,[.025,.975]).tolist()
        direction='behind' if interval[1]<0 else 'ahead' if interval[0]>0 else 'unresolved'
    return dict(pp=float(pp),se=sd,interval=interval,direction=direction)

def rows(panel):
    a=[]
    for j in AGES:
        c=[]
        for m in (FORK,PLAIN):
            z=np.stack([panel[m,j][k][:,-1] for k in OUTCOMES],axis=-1)
            assert z.shape==(5,4096,3) and np.isin(z,[0,1]).all() and (z.sum(-1)==1).all()
            c.append(z.sum((0,1)).tolist())
        a.append(c)
    return a

def stats(x,slots):
    check_slots(slots)
    assert TASKS[-1]=='rj45' and SIZES[-1]==7651
    assert x.shape==(5,5,4096,8) and (SEED,REPS)==(8025129,5000)
    rng=np.random.default_rng(SEED)
    all_tasks=np.zeros((REPS,len(AGES)))
    for task,k in enumerate(SIZES):
        n,s=grouped(x[:,task],slots[:,task])
        assert len(n)==k and n.sum()==20480 and n.max()<=12
        Z=draw(n,s,rng,REPS)
        all_tasks+=Z
    r=assess(x[:,-1].mean()*100,Z.mean(1)*100)
    original=dict(seed=SEED,reps=REPS,clusters=list(SIZES),
                  **family(x.mean((0,1,2))*100,all_tasks*20.))
    return r,original

def check(t,base):
    assert (t['seed'],t['reps'],t['slots'])==(SEED,REPS,SIZES[-1])
    assert t['gate']==base['gate'] and t['epochs']==list(AGES)
    y=np.asarray(t['tasks'])
    assert y.shape==(8,2,3) and y.dtype.kind in 'iu' and (y>=0).all() and (y.sum(2)==20480).all()
    assert tuple(t['outcomes'])==OUTCOMES and tuple(t['order'])==(FORK,PLAIN)
    for h,j in enumerate(AGES):
        for q,m in enumerate((FORK,PLAIN)):
            row=base['totals'][label(m,j)]
            assert y[h,q].tolist()==[row[k][-1] for k in ('by_task','safety','timeout')]
        assert (y[h,0]-y[h,1]).tolist()==[base['pairs'][str(j)][k]['by_task'][-1] for k in OUTCOMES]
    v=t['estimate']
    assert abs(v['pp']-(y[:,0,0]-y[:,1,0]).mean()/204.8)<1.e-11
    assert np.isfinite(v['se']) and v['se']>=0
    if v['se']<=1.e-11:
        assert v['interval'] is None and v['direction']=='undefined'
    else:
        a,b=v['interval']
        assert -100<=a<=b<=100
        assert v['direction']==('behind' if b<0 else 'ahead' if a>0 else 'unresolved')
    return y

def run(root,folder):
    import torch
    torch.set_num_threads(2)
    f=folder/'fixedFull80.json'
    base=json.loads(f.read_bytes())
    verify(base)
    d,panel,slots=collect(root,AGES)
    for key,value in json.loads(json.dumps(d,allow_nan=False)).items():
        if key=='files':
            for name,h in value.items():
                assert base[key][name]==h
        else:
            assert base[key]==value,key
    assert paired(panel,AGES)==base['pairs']
    x=np.stack([panel[FORK,j]['clean'].astype(np.int8)-panel[PLAIN,j]['clean'] for j in AGES],axis=-1)
    value,primary=stats(x,slots)
    match(primary,base['stats'])
    t=dict(seed=SEED,reps=REPS,slots=SIZES[-1],epochs=list(AGES),tasks=rows(panel),
           source=sha256(f.read_bytes()).hexdigest(),gate=d['gate'],estimate=value,
           outcomes=list(OUTCOMES),order=[FORK,PLAIN])
    check(t,base)
    return t

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,allow_nan=False))
