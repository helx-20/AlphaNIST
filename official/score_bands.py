"""Attribute fixed-policy gains to pre-action risk bands using archived scores only."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

import catalog_suite
import replica_suite
from fixed_five import verify,STAMP,TASKS
from replica_choice import freeze,check,CONTROL
from replica_metric import check_slots
from route_holdout import mixed
from state_risk import digest

ARCHIVE='1d3679bf37be5ec6c6ae102e8230dfd7ec5531132fb58f38576b1ff3c3b6eff1'
SOURCE='flowplain59'
GROUPS=('global','by_task')


def top(x):
    """Return exactly one tenth of the lane mass, retaining all equal scores symmetrically."""
    assert x.size>0 and x.size%10==0 and np.isfinite(x).all() and 0<=x.min()<=x.max()<=1
    count=x.size//10
    value=np.partition(x.ravel(),x.size-count)[x.size-count]
    gt=x>value
    eq=x==value
    a,b=int(gt.sum()),int(eq.sum())
    f=(count-a)/b
    assert a<count<=a+b and 0<f<=1
    w=gt.astype(np.float64)+eq*f
    assert abs(w.sum()-count)<1.e-8
    return w,dict(cut=float(value),above=a,equal=b,fraction=f)


def signature(x):
    return sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()


def grouping(x):
    assert x.ndim==3 and x.shape[:2]==(5,5)
    w,cut=top(x)
    rows=[top(x[:,i,:]) for i in range(5)]
    arrays=dict(global_=w,by_task=np.stack([z[0] for z in rows],axis=1))
    arrays['global']=arrays.pop('global_')
    proof={}
    for k in GROUPS:
        y=arrays[k]
        v=y.sum((0,2))
        assert y.shape==x.shape and abs(y.sum()-y.size/10)<1.e-8
        if k=='by_task':
            np.testing.assert_allclose(v,y.size/50,rtol=0,atol=1.e-8)
        proof[k]=dict(weight=signature(y),mass=v.tolist(),cuts=[cut] if k=='global' else [z[1] for z in rows])
    return arrays,proof


def scores(root,report,slots):
    """Both recorded runs start at exactly the same test inputs. No routed outcome enters the analysis."""
    rows=verify(report)
    check_slots(slots)
    ref=Path('routeTest64-'+SOURCE+'.json')
    assert digest(ref)==ARCHIVE
    a=json.loads(ref.read_bytes())
    file=Path('routeLock64-'+SOURCE+'.json')
    lock=json.loads(file.read_bytes())
    assert a['manifest']==STAMP and a['models']==lock['proof'] and a['validation_lock']==digest(file)
    tapes={}
    for k in ('start','step'):
        evidence,_,first,_=mixed(root,SOURCE,k,lock,digest(file),rows,slots)
        assert evidence==a['routing'][k] and first.shape==slots.shape
        tapes[k]=first
    x=tapes['start']
    assert np.array_equal(x,tapes['step'])
    w,proof=grouping(x)
    return w,dict(archive=ARCHIVE,score=signature(x),groups=proof)


def sample(matrix,slots,reps):
    """Joint means, stratified by test table and task, clustered by initial slot."""
    assert matrix.ndim==4 and matrix.shape[:-1]==slots.shape and slots.shape[:2]==(5,5)
    assert np.isfinite(matrix).all() and reps>0 and reps%100==0
    out=np.zeros((reps,matrix.shape[-1]))
    rng=np.random.default_rng(7341)
    for x,ids in zip(matrix,slots,strict=True):
        for row,ix in zip(x,ids,strict=True):
            distinct,inv=np.unique(ix,return_inverse=True)
            n=np.bincount(inv)
            y=np.stack([np.bincount(inv,weights=v) for v in row.T],axis=1)
            for i in range(0,reps,100):
                picks=rng.integers(0,len(distinct),size=(100,len(distinct)))
                c=np.stack([np.bincount(v,minlength=len(n)) for v in picks]).astype(float)
                out[i:i+100]+=(c@y)/(c@n)[:,None]
    return out/25


def measure(y,w):
    """Pooled counts per training pair. Input is pair x [uniform, winner] x bank x task x lane."""
    assert y.ndim==5 and y.shape[1:]==(2,*w.shape) and np.isin(y,[0,1,2]).all()
    assert w.min()>=0 and w.max()<=1 and w.sum()>0
    left,right=y[:,0],y[:,1]
    def reduce(z):
        return float(np.sum(w*z.mean(0)))
    def tasks(z):
        return (w*z.mean(0)).sum((0,2)).tolist()
    a=left==0
    b=right==0
    delta=b.astype(float)-a
    n=float(w.sum())
    lost=reduce(a&~b)
    won=reduce(~a&b)
    before=reduce(~a)
    after=reduce(~b)
    safety=reduce((left==1).astype(float)-(right==1))
    timeout=reduce((left==2).astype(float)-(right==2))
    net=reduce(delta)
    by_task=tasks(delta)
    np.testing.assert_allclose([won-lost,before-after,sum(by_task),safety+timeout],net,rtol=0,atol=1.e-8)
    return dict(n=n,uniform_fail=before,selected_fail=after,won=won,lost=lost,net=net,
                less_safety=safety,less_timeout=timeout,per_10k=10000*net/n,by_task=by_task,
                uniform_by_task=tasks(~a),selected_by_task=tasks(~b),mass=w.sum((0,2)).tolist())


def interval(z):
    assert z.ndim==1 and np.isfinite(z).all()
    return np.percentile(z,[2.5,97.5]).tolist()


def summarize(y,slots,weights,reps=5000):
    assert set(weights)==set(GROUPS)
    assert all(w.shape==slots.shape and abs(w.mean()-.1)<1.e-12 for w in weights.values())
    whole=measure(y,np.ones_like(slots,dtype=float))
    delta=((y[:,1]==0).astype(np.float64)-(y[:,0]==0)).mean(0)
    matrix=[delta]
    for k in GROUPS:
        matrix.extend((weights[k],delta*weights[k]))
    samples=sample(np.stack(matrix,-1),slots,reps)
    overall=interval(samples[:,0]*100)
    result={}
    for i,k in enumerate(GROUPS):
        w=weights[k]
        hi,lo=measure(y,w),measure(y,1-w)
        for key in set(whole)-{'per_10k'}:
            np.testing.assert_allclose(np.add(hi[key],lo[key]),whole[key],rtol=0,atol=1.e-8)
        mass=samples[:,1+2*i]
        z=samples[:,2+2*i]
        assert np.all((mass>0)&(mass<1))
        a=z/mass*10000
        b=(samples[:,0]-z)/(1-mass)*10000
        result[k]=dict(high=hi,other=lo,uniform_share=hi['uniform_fail']/whole['uniform_fail'] if whole['uniform_fail'] else None,
                       difference=hi['per_10k']-lo['per_10k'],ci_high=interval(a),ci_other=interval(b),
                       ci_difference=interval(a-b))
    return dict(overall=whole,ci_pp=overall,groups=result)


def check_endpoint(saved,raw):
    """study() does not add the two official baseline differences that run() saves."""
    assert saved['at']==raw['at']==59000
    assert set(saved)==set(raw)|{'proof','effect','passed','change'}
    assert set(raw['totals'])==set(raw['order'])
    totals={}
    for name,t in raw['totals'].items():
        assert 'vs_start' not in t and 'vs_official59' not in t
        totals[name]=dict(t,vs_start=t['success']-100823,vs_official59=t['success']-100834)
    for k,v in dict(raw,totals=totals).items():
        assert saved[k]==v,k


def run(root,number):
    lock=Path('replicaChoice63.json')
    choice=json.loads(lock.read_bytes())
    m=check(choice)
    assert m=='flowplain'
    assert number in (0,1,2)
    if number==0:
        path=Path('catalog59.json')
        saved=json.loads(path.read_bytes())
        r,panel,slots=catalog_suite.study(root,59000)
        assert freeze(r)==choice and all(saved[k]==v for k,v in r.items())
        y=np.stack([panel[k][0] for k in (CONTROL,m)])[None]
        ref=saved['pairs'][m+'_minus_'+CONTROL]['outcomes']['clean']
        seeds=[66]
        expected=ref['macro']['interval']
        gains=[ref['net']]
    else:
        path=Path(f'replicaRound{number}.json')
        saved=json.loads(path.read_bytes())
        r,p,slots=replica_suite.study(root,number,59000)
        check_endpoint(saved,r)
        assert r['choice']==digest(lock)
        y=p[:,:,0]
        seeds=saved['seeds']
        expected=saved['effect']['ci']['macro']['interval']
        gains=[v['net'] for v in saved['effect']['pairs']]
    w,proof=scores(root,r,slots)
    if number:
        orig=json.loads(Path('scoreBands63r0.json').read_bytes())
        assert orig['proof']==proof and orig['choice']==digest(lock) and orig['manifest']==STAMP
    rows=[{k:measure(x[None],weights) for k,weights in w.items()} for x in y]
    out=summarize(y,slots,w)
    assert all(v==int((a[1]==0).sum())-int((a[0]==0).sum()) for a,v in zip(y,gains,strict=True))
    assert out['overall']['net']==sum(gains)/len(gains)
    np.testing.assert_allclose(out['ci_pp'],expected,atol=1.e-10,rtol=0)
    return dict(report=digest(path),choice=digest(lock),method=m,at=59000,manifest=STAMP,
                proof=proof,round=number,seeds=seeds,reps=5000,net=gains,individual_high=rows,**out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
