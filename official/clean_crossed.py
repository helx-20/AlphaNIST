"""W113, at fixed actions' noise scale within each solver comparison. No extra rollouts."""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
from clean_panel import parse, CERT, SEEDS, TASKS, digest
from clean_pair import classes
from clean_leaders import RUNS, load

SOURCE='7278f56eafbc6d8ca375111cd40a1ab718e3bfbfbc0090688ea6f9e0c530dbc9'
OLD_STD='d1eec1cb7cc12e0df9913b727ff0a520fc37e0d44f5cd8aeb7c3c8dc5adfa340'
TAGS=('legacy_native','legacy_half','revised_native','revised_half')
KEYS=('old_noise','new_noise','native_solver','half_solver','interaction')
Z=NormalDist().inv_cdf(1-.025/len(KEYS))
D=np.array([[-1,1,0,0],[0,0,-1,1],[-1,0,1,0],[0,-1,0,1],[1,-1,-1,1]])


def measure(x,slots):
    assert slots.ndim==1 and x.shape==(len(slots),4)
    assert np.isin(x,range(4)).all() and np.issubdtype(slots.dtype,np.integer)
    _,ix=np.unique(slots,return_inverse=True)
    n=np.bincount(ix)
    k=len(n)
    assert k>1
    z=(x==0).astype(int) @ D.T
    assert np.array_equal(z[:,4],z[:,1]-z[:,0]) and np.array_equal(z[:,4],z[:,3]-z[:,2])
    r=np.zeros((k,5))
    np.add.at(r,ix,z)
    r-=n[:,None]*z.mean(0)
    return k,k/(k-1)*(r*r).sum(0)


def summary(x):
    assert x.ndim==2 and x.shape[1]==4 and np.isin(x,range(4)).all()
    y=(x==0).astype(int)
    cells=np.bincount((y@[8,4,2,1]).astype(int),minlength=16)
    counts=np.stack([np.bincount(z.astype(int),minlength=4) for z in x.T])
    assert np.all(counts.sum(1)==cells.sum())
    return dict(n=len(x),counts=counts.tolist(),delta=(D@counts[:,0]).tolist(),cells=cells.tolist())


def verify_actor(root):
    from quiet_scale import load as model, ORIGINAL, endpoint, stamp, identical, STD
    k='quietfive113'
    org=RUNS[1]
    f=root/org['model']
    g=endpoint(root,k)
    assert digest(f)==org['sha']==ORIGINAL and digest(g)==OLD_STD
    a=model(f)['actor_state_dict']
    alt=model(g)
    assert alt['diagnostic']==stamp(k)
    b=alt['actor_state_dict']
    assert a.keys()==b.keys() and len(a)==27 and STD in a
    a[STD].mul_(.5)
    assert all(identical(a[t],b[t]) for t in a)
    return a[STD].detach().cpu().numpy()


def read(root):
    expected=verify_actor(root)
    history=load(Path(__file__).with_name('quietCheck136.json'),SOURCE)
    spec=RUNS[1]
    files=[]
    cert=root/'screen130/v1'
    screen=load(cert/'screen130.json',CERT)
    output=[]
    for k,(s,ref) in enumerate(zip(SEEDS[1:],history['records'],strict=True),1):
        gpu=[0,0,1,0,1][k-1]
        assert s==ref['seed']
        entry=dict(seed=s,gpu=gpu)
        mask=cert/f'mask{k}.bin'
        assert digest(mask)==screen['rows'][k]['mask']
        blocked=np.fromfile(mask,dtype=np.uint8).astype(bool)
        assert blocked.shape==(8192,)
        arrays=[]
        for h,(old,new,actor) in enumerate([(spec['old'],spec['key'],spec['sha']),('quietfive113','oldw113h',OLD_STD)]):
            p=root/'fiveBanks'/str(s)/(old+'.json')
            q=root/'clean132'/new/(str(s)+'.json')
            item=ref['models'][old]
            a=load(p,item['record'])
            assert ref['logs'][old]['gpu']==gpu and item['sha']==actor
            rec,ids,y=parse(q,screen,k,spec['sha'],[1.,.5][h])
            assert rec['node']=='original' and int(rec['device'][1])==gpu
            b=load(q,rec['sha'])
            assert a['bank']==b['bank']==ref['bank'] and a['quick_per_task']==4096 and a['horizon_steps']==375
            if h:
                assert np.array_equal(expected.reshape(-1),np.asarray(b['applied_std'],np.float32))
            for j,(u,v) in enumerate(zip(a['trials'],b['trials'],strict=True)):
                assert u['seed']==v['seed']==s+j and u['initial']==ref['initial'][j]
                assert u['sha']==actor and u['factor']==.9 and u['excluded']==0
                assert all(u[t]==v[t] for t in ('lane','flags','task','names'))
            initial=np.array([u['slots'] for u in a['trials']])
            assert initial.shape==(8,2560) and initial.min()>=0 and initial.max()<8192
            assert not blocked[ids].any() and np.array_equal(initial!=ids,blocked[initial])
            diff=np.array([u!=v for u,v in zip(ref['initial'],rec['inputs'],strict=True)])
            assert np.array_equal(diff,(initial!=ids).any(1))
            if h:
                assert np.array_equal(initial,base) and np.array_equal(ids,arr)
                assert inputs==rec['inputs']
            else:
                base,arr,inputs=initial,ids,rec['inputs']
            z=classes(np.asarray([u['outcome'] for u in a['trials']]).reshape(-1,5))
            assert int((z==0).sum())==item['success']
            arrays.extend((z,classes(y)))
            entry[TAGS[h]]=item['record']
            entry[TAGS[2+h]]=rec['sha']
        files.append(entry)
        x=np.stack(arrays,1)[:,[0,2,1,3]]
        output.append((x,base.ravel(),arr.ravel(),np.repeat(~diff,2560)))
    return output,files


def run(root):
    inputs,files=read(root)
    x,slots,new,identical=(np.concatenate(z) for z in zip(*inputs))
    match=slots==new
    assert x.shape==(102400,4) and match.sum()==102391 and identical.sum()==81920
    assert not (identical&~match).any()
    all4=summary(x)
    keep=summary(x[match])
    assert [a[0] for a in all4['counts'][:3]]==[101833,102138,101821]
    error=np.zeros(5)
    k=0
    t=np.tile(np.repeat(np.arange(5),512),8)
    for rows,a,b,_ in inputs:
        for j in range(5):
            m=(t==j)&(a==b)
            n,v=measure(rows[m],a[m])
            k+=n
            error+=v
    assert k==37528
    task={name:summary(x[np.tile(t==j,5)]) for j,name in enumerate(TASKS)}
    assert np.array_equal(np.sum([r['counts'] for r in task.values()],0),all4['counts'])
    factor=100/keep['n']
    items={}
    for key,d,e in zip(KEYS,keep['delta'],error,strict=True):
        u=d*factor
        se=e**.5*factor
        items[key]=dict(n=d,pp=u,se=se,ci=[u-Z*se,u+Z*se])
    return dict(order=TAGS,labels=['success','overforce','other_safety','timeout'],key=KEYS,
                legacy=SOURCE,screen=CERT,files=files,actors=[RUNS[1]['sha'],OLD_STD],critical=Z,
                whole=all4,kept=keep,replaced=summary(x[~match]),identical_batch=summary(x[identical]),
                slots=k,items=items,task=task)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
