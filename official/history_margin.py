"""Paired differences for overlapping four-checkpoint windows on the same initial slots."""
import json
from pathlib import Path
import sys
import numpy as np

from fixed_five import SEEDS
from history_window import collect,file,N
from rank_sensitivity import draw
from replica_metric import check_slots
from search_scoring import batch
from slowdown import outcomes
from training_history import trials,read


def label(method,a):
    assert method in ('official','risk') and a>=55 and type(a) is int
    if method=='official':
        if a<=59:
            return 'adaptive'+str(a)
        if a<=69:
            return 'span'+str(a)
        return f'a{73+4*((a-70)//4)}ppo{a}'
    if a<=58:
        return 'flowplain'+str(a)
    if a<=64:
        return 'growplain'+str(a)
    if a<=68:
        return 'moreplain'+str(a)
    return f'r73plain{a}' if a<=72 else f's{76+4*((a-73)//4)}plain{a}'


def masks(root,method,row,align):
    a=row['age']//1000
    key=label(method,a)
    arrays=[]
    slots=[]
    for bank,h in zip(SEEDS,row['records'],strict=True):
        path=root/'fiveBanks'/str(bank)/(key+'.json')
        r=trials(path,bank,a)
        assert r['alignment']==align[str(bank)] and r['model']==row['policy'] and r['record']==h
        item,stamp=read(path)
        assert stamp==h and all(x['sha']==row['policy'] for x in item['trials'])
        y=item['trials']
        outcome,_=outcomes(np.asarray([x['outcome'] for x in y]),np.asarray([x['length'] for x in y]))
        arrays.append(batch(outcome))
        slots.append(batch([x['slots'] for x in y]))
    where=np.stack(slots)
    check_slots(where)
    values=np.stack(arrays)
    assert (values==0).sum((0,2)).tolist()==row['by_task']
    return values,where


def moving(data):
    """The common 54k start contributes a zero difference. No earlier points enter."""
    x=np.asarray(data,dtype=np.float64)
    assert x.ndim in (1,2) and np.isfinite(x).all() and x.shape[-1]>0
    return np.stack([x[...,max(0,i-3):i+1].sum(axis=-1)/min(i+2,4) for i in range(x.shape[-1])],axis=-1)


def paired(raw,slots,net,reps):
    x=np.stack(raw,axis=-1)
    assert x.shape==(5,5,4096,len(net))
    assert x.sum((0,1,2)).tolist()==net
    sampled=draw(x,slots,reps)
    exact=np.asarray(net)*100./N
    assert sampled.shape==(reps,len(net))
    point=moving(exact)
    smoothed=moving(sampled)
    intervals=np.percentile(sampled,[2.5,97.5],axis=0).T
    single=np.percentile(smoothed,[2.5,97.5],axis=0).T
    radius=float(np.percentile(np.abs(smoothed-point).max(axis=1),95))
    rows=[]
    for i,a in enumerate(range(55,55+len(net))):
        rows.append(dict(age=a*1000,net=net[i],raw_pp=float(exact[i]),raw_interval=intervals[i].tolist(),
                         n=min(i+2,4),mean_net=sum(net[max(0,i-3):i+1])/min(i+2,4),pp=float(point[i]),interval=single[i].tolist(),
                         simultaneous=[float(point[i]-radius),float(point[i]+radius)]))
    return rows,radius


def run(root,reps=5000):
    d,h=file('historyWindow72')
    ages=tuple(d[t][-1]['age']//1000 for t in ('official','risk','cool'))
    assert d==collect(*ages) and d['official'][0]==d['risk'][0] and d['first_age']==54000
    pairs=list(zip(d['official'][1:],d['risk'][1:]))
    assert len(pairs)==min(ages[:2])-54
    diffs=[]
    nets=[]
    detail=[]
    for age,(left,right) in enumerate(pairs,55):
        assert left['age']==right['age']==age*1000
        base,slots=masks(root,'official',left,d['alignment'])
        variant,other=masks(root,'risk',right,d['alignment'])
        assert np.array_equal(slots,other)
        v=[(variant==i).astype(np.int8)-(base==i).astype(np.int8) for i in range(3)]
        assert not np.any(sum(v))
        diffs.append(v[0])
        nets.append(right['success']-left['success'])
        detail.append(dict(safety=int(v[1].sum()),timeout=int(v[2].sum()),
                           wins=int((v[0]>0).sum()),losses=int((v[0]<0).sum()),
                           task=v[0].sum((0,2)).tolist(),bank=v[0].sum((1,2)).tolist()))
    rows,radius=paired(diffs,slots,nets,reps)
    for r,info,(left,right) in zip(rows,detail,pairs,strict=True):
        assert r['net']==info['wins']-info['losses']==-info['safety']-info['timeout']
        assert r['n']==right['n']==left['n'] and left['included']==right['included']
        assert r['mean_net']==(right['sum_success']-left['sum_success'])/r['n']
        assert abs(r['pp']-100*(right['mean']-left['mean']))<1e-11
        r.update(info)
    return dict(history=h,trials=N,slots=37530,bootstrap=reps,simultaneous_radius=radius,contrasts=rows)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
