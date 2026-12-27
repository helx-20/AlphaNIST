"""Paired comparisons with the one common frozen target across all training ages."""
import sys,json
from pathlib import Path
import numpy as np
from state_risk import digest
from global_suite import lanes,outcomes,batch,BANKS
from slot_probe import read
from replica_metric import check_slots
from probe_stats import intervals
from aim_panel import AGES,label,reference,evidence,NEW,LOCK
from aim_effects import draw_by_task,SEED

METHODS=('plain','baseredo',*NEW)
TAGS=('P','E','I','J','K','L')
assert METHODS==('plain','baseredo','aimzero','aimstep','rayzero','raystep')
GOAL='vgoal72'
DIRECT='ec60bd09be192a977171e7e45c7ada0b53a5eb1a31fe850ffb4fe0c568d5e2da'
WINDOWS={'eight':slice(None),'last':slice(4,None)}
NAMES=tuple(k+'_'+m for k in TAGS for m in WINDOWS)
MATCH=('seed','factor','initial','names','task','lane','slots')


def record(root,bank,key,ref=None):
    seed=bank['seed']
    folder=root/'fiveBanks'/str(seed)
    path=folder/(key+'.json')
    info=bank['models'][key]
    assert digest(path)==info['record']
    rows=json.loads(path.read_bytes())['trials']
    meta=[{k:r[k] for k in MATCH} for r in rows]
    assert len(rows)==8 and all(t['seed']==seed+j and t['factor']==.9 and t['sha']==info['sha'] for j,t in enumerate(rows))
    if ref is not None:
        assert meta==ref
    status,_=outcomes(np.asarray([r['outcome'] for r in rows]),np.asarray([r['length'] for r in rows]))
    y=lanes(path,info,batch(status)==0)[0]
    assert y.shape==(5,4096) and np.isin(y,(0,1,2)).all()
    return y,meta


def pack(root):
    files={'AIM_TRAIN_CN.md':LOCK,'targetFive93.json':DIRECT}
    goal=read('targetFive93.json',files)
    full=read('aimFull80.json',files)
    assert full['seal']==LOCK and goal['totals'][GOAL]['success']==101368
    sheets={}
    for a in AGES:
        p=read(reference(a),files)
        assert files[reference(a).name]==full['files'][reference(a).name]
        assert p==evidence(a) and p['seal']==LOCK
        sheets[a]=p
    common=[]
    slots=[]
    trained=[]
    for i,(s,h) in enumerate(BANKS.items()):
        r=goal['records'][i]
        assert r['seed']==s and r['bank']==h and digest(root/'fiveBanks'/str(s)/'bank.pt')==h
        y,keys=record(root,r,GOAL)
        common.append(y)
        slots.append(batch([t['slots'] for t in keys]))
        z=[]
        for m in METHODS:
            for a in AGES:
                key=label(m,a)
                b=sheets[a]['records'][i]
                assert all(b[k]==r[k] for k in ('seed','bank','initial','slots'))
                assert b['logs'][key]['gpu']==r['logs'][GOAL]['gpu']==[0,0,1,0,1][i]
                assert b['models'][key]['sha']==full['training'][key]['sha']
                z.append(record(root,b,key,keys)[0])
        trained.append(np.stack(z,-1))
    slots=np.stack(slots)
    check_slots(slots)
    y=np.stack(common)
    z=np.stack(trained)
    for j,k in enumerate(('by_task','safety','timeout')):
        assert (y==j).sum((0,2)).tolist()==goal['totals'][GOAL][k]
        values=[full['totals'][label(m,a)][k] for m in METHODS for a in AGES]
        assert (z==j).sum((0,2)).T.tolist()==values
    return y,z,slots,files


def means(x):
    assert x.shape[-1]==48
    a=x.reshape(*x.shape[:-1],6,8)
    return {name+'_'+k:a[...,i,s].mean(-1) for i,name in enumerate(TAGS) for k,s in WINDOWS.items()}


def analyze(y,z,slots,reps=5000):
    assert y.shape==slots.shape==z.shape[:-1] and z.shape[-1]==48
    assert np.isin(y,[0,1,2]).all() and np.isin(z,[0,1,2]).all()
    # Subtract the single fixed observation before resampling. No replicated draws of the target.
    d=(z==0).astype(np.int8)-(y[...,None]==0)
    x=means(d.mean((0,1,2))*100.)
    result=intervals(x,means(draw_by_task(d,slots,reps).mean(0)),NAMES)
    mat=np.stack([((y[...,None]==i)&(z==j)).sum((0,2)) for i in range(3) for j in range(3)])
    mat=mat.reshape(3,3,5,6,8).transpose(3,4,2,0,1)
    assert mat.shape==(6,8,5,3,3)
    np.testing.assert_array_equal(mat.sum(-1),np.broadcast_to(
        np.stack([(y==j).sum((0,2)) for j in range(3)],axis=-1),(6,8,5,3)))
    np.testing.assert_array_equal((mat[...,1:,0].sum(-1)-mat[...,0,1:].sum(-1)).sum(2).ravel(),
                                  d.sum((0,1,2)))
    return dict(**result,counts=mat.tolist(),draws=reps,seed=SEED,methods=METHODS,tags=TAGS,ages=AGES,
                outcomes=['clean','safety','timeout'],trials=slots.size,reference=GOAL)


if __name__=='__main__':
    assert len(sys.argv)==2
    y,z,slots,files=pack(Path(sys.argv[1]))
    print(json.dumps(dict(files=files,**analyze(y,z,slots)),indent=1,allow_nan=False))
