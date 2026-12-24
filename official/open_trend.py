"""Joint open-entropy curves. Every bootstrap sample uses identical resampled slots at every age."""
import json
from pathlib import Path
import sys

import numpy as np

from five_banks import OFFICIAL
from fixed_five import STAMP,SEEDS,TASKS,verify
from history_window import SNAP,N,file
from rank_sensitivity import draw
from replica_metric import check_slots
from search_scoring import batch
from slowdown import outcomes
from training_history import trials,read

ARMS=('official','plain','tree')
PAIRS=(('plain','official'),('tree','official'),('tree','plain'))
BASE=54


def identity(m,a):
    """Never use the terminal cooldown of an earlier leg as a point on the open trajectory."""
    assert m in ARMS and type(a) is int and a>=BASE
    if a==BASE:
        return 'officialFive','official',None
    if m=='official':
        if a<=59:
            return 'catalog'+str(a),'adaptive'+str(a),54
        if a<=69:
            return f'long69span{a}',f'span{a}',59
        k=69+4*((a-70)//4)
        return f'stride{k+4}ppo{a}',f'a{k+4}ppo{a}',k
    if a<=58:
        return f'catalog{a}',f'flow{m}{a}',54
    if a<=64:
        return f'grow{a}',f'grow{m}{a}',58
    if a<=68:
        return f'long69more{m}{a}',f'more{m}{a}',64
    k=68+4*((a-69)//4)
    if a<=72:
        return f'reach73{m}{a}',f'r73{m}{a}',k
    return f'steady{k+4}{m}{a}',f's{k+4}{m}{a}',k


def collect_one(root,m,a,parent,align,inputs,anchor):
    stem,key,start=identity(m,a)
    d,h=file(stem)
    verify(d)
    assert inputs.setdefault(stem,h)==h and d['machine']=='original'
    t=d['training'][key]
    x=d['totals'][key]
    assert t['sha']==x['sha']
    if start is None:
        assert t['sha']==OFFICIAL and parent is None
    else:
        assert d['at']==t['age']==1000*a and t['parent']==parent
        if not (m=='official' and a<=59):
            assert t['entropy_on']==(a-start)*1000 and t['entropy_off']==0
    paths=[]
    outcomes_by_bank=[]
    slots=[]
    for ordinal,(seed,r) in enumerate(zip(SEEDS,d['records'],strict=True)):
        loc=root/'fiveBanks'/str(seed)/(key+'.json')
        if start is None and ordinal==0:
            loc=root/'validation8741'/'balancedStableA-54000.json'
        proof=r['models'][key]
        z=trials(loc,seed,a)
        assert r['seed']==seed and z['model']==proof['sha']==x['sha']
        assert z['alignment']==align[str(seed)] and z['by_task']==proof['by_task']
        v,digest=read(loc)
        assert digest==proof['record']==z['record']
        paths.append(digest)
        parts=v['trials']
        y,_=outcomes(np.array([g['outcome'] for g in parts]),np.array([g['length'] for g in parts]))
        outcomes_by_bank.append(batch(y))
        slots.append(batch([g['slots'] for g in parts]))
    y=np.stack(outcomes_by_bank)
    slots=np.stack(slots)
    assert y.shape==slots.shape==(5,5,4096) and np.isin(y,[0,1,2]).all()
    check_slots(slots)
    assert len(set(paths))==5
    for j,what in enumerate(['by_task','safety','timeout']):
        assert (y==j).sum((0,2)).tolist()==x[what]
    if anchor is not None:
        assert anchor['policy']==x['sha'] and anchor['records']==paths and anchor['by_task']==x['by_task']
    assert x['success']==int((y==0).sum())==sum(x['by_task'])
    point=dict(age=a*1000,key=key,sha=x['sha'],start=start,success=x['success'],safety=sum(x['safety']),
               timeout=sum(x['timeout']),by_task=x['by_task'],records=paths)
    return point,y==0,slots


def window(a):
    assert a>=BASE
    return list(range(max(BASE,a-3),a+1))


def family(points,indices,samples):
    assert tuple(indices)==ARMS and len(points)==samples.shape[1]
    assert samples.ndim==2 and np.isfinite(samples).all() and len(samples)>=100
    levels=np.array([[r[k] for k in ['success','safety','timeout']] for r in points])
    assert np.all(levels.sum(axis=1)==N)
    task=np.array([r['by_task'] for r in points])
    assert np.array_equal(task.sum(axis=1),levels[:,0])
    arm={}
    for name,ix in indices.items():
        out=[]
        assert list(ix)==list(range(BASE,max(ix)+1))
        for a,j in ix.items():
            ids=[ix[k] for k in window(a)]
            s=int(levels[ids,0].sum())
            assert points[j]['age']==a*1000
            out.append(dict(age=a*1000,i=j,success=int(levels[j,0]),mean=s/(1024*len(ids)),sum_success=s,
                            n=len(ids),start=window(a)[0]*1000))
        arm[name]=out
    errors=[]
    contrasts={}
    def add(name,first,last,a,b):
        assert len(first)==len(last)>0
        n=len(first)
        diff=levels[first].sum(0)-levels[last].sum(0)
        tasks=task[first].sum(0)-task[last].sum(0)
        assert diff.sum()==0 and diff[0]==tasks.sum()
        obs=float(diff[0]/(1024*n))
        z=(samples[:,first].sum(1)-samples[:,last].sum(1))/n
        errors.append(abs(z-obs))
        assert name not in contrasts
        contrasts[name]=dict(age=a*1000,reference=b*1000,n=n,pp=obs,net=int(diff[0]),
                             safety=int(diff[1]),timeout=int(diff[2]),task=tasks.tolist(),
                             single=np.percentile(z,[2.5,97.5]).tolist())
    for name,ix in indices.items():
        for a in list(ix)[1:]:
            if a>=BASE+4:
                add(f'{name}.{a}.four',[ix[a]],[ix[a-4]],a,a-4)
            if a>=BASE+7:
                add(f'{name}.{a}.blocks',[ix[k] for k in window(a)],[ix[k] for k in window(a-4)],a,a-4)
    for x,y in PAIRS:
        for a in range(BASE+1,min(max(indices[x]),max(indices[y]))+1):
            f,g=indices[x],indices[y]
            add(f'{x}-{y}.{a}.level',[f[a]],[g[a]],a,a)
            add(f'{x}-{y}.{a}.mean',[f[k] for k in window(a)],[g[k] for k in window(a)],a,a)
    assert len(errors)==len(contrasts)>0
    radius=float(np.percentile(np.max(errors,axis=0),95))
    for c in contrasts.values():
        c['simultaneous']=[c['pp']-radius,c['pp']+radius]
    return dict(series=arm,contrasts=contrasts,radius=radius,comparisons=len(contrasts))


def run(root,last):
    assert len(last)==3 and min(last)>=61
    d,h=file('trainingHistory72')
    assert h==SNAP and d['manifest']==STAMP and tuple(d['tasks'])==TASKS
    anchors={m:{v['age']//1000:v for v in d[k]} for m,k in [('official','official'),('plain','risk')]}
    inputs={'trainingHistory72':h}
    points=[]
    data=[]
    indices={}
    slots=None
    for m,n in zip(ARMS,last,strict=True):
        ix=indices[m]={}
        for a in range(BASE,n+1):
            if a==BASE and points:
                ix[a]=0
                continue
            _,_,start=identity(m,a)
            parent=None if start is None else points[ix[start]]['sha']
            point,y,where=collect_one(root,m,a,parent,d['alignment'],inputs,anchors.get(m,{}).get(a))
            if slots is None:
                slots=where
            assert np.array_equal(slots,where)
            ix[a]=len(points)
            points.append(point)
            data.append(y)
    assert len(points)==len(set(t['sha'] for t in points))==1+sum(n-BASE for n in last)
    samples=draw(np.stack(data,axis=-1).astype(np.int8),slots,5000)
    return dict(inputs=inputs,manifest=STAMP,tasks=list(TASKS),trials=N,bootstrap=5000,slots=37530,
                through=list(last),points=points,**family(points,indices,samples))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),list(map(int,sys.argv[2:]))),indent=2,allow_nan=False))
