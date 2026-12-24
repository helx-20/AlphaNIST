"""Joint open-entropy curves. Every bootstrap sample uses identical resampled slots at every age."""
import json
from pathlib import Path
import sys

import numpy as np

from five_banks import OFFICIAL
from fixed_five import STAMP,SEEDS,TASKS,verify
from history_window import SNAP,N,file
from rank_sensitivity import draw_by_task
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
    return point,y,slots


def window(a):
    assert a>=BASE
    return list(range(max(BASE,a-3),a+1))


def peaks(arms,indices,samples):
    """Protect adaptive choice of an earlier window within the current report, including ties."""
    errors=[]
    n=0
    rows={}
    for m in ARMS:
        full={z['age']//1000:z for z in arms[m] if z['n']==4}
        end=max(full)
        assert list(full)==list(range(BASE+3,end+1)) and len(full)>=5
        centers=np.array([x['mean'] for x in full.values()])
        sims={a:samples[:,[indices[m][v] for v in window(a)]].mean(axis=1) for a in full}
        # Exactly the maximum absolute centered error for any within-arm pair.
        errors.append(np.ptp(np.column_stack(list(sims.values()))-centers,axis=1))
        n+=len(full)*(len(full)-1)//2
        def best(exclude):
            valid=[a for a in full if a<=end-exclude]
            # Ties go to the earliest window, based on exact integer successes.
            return max(valid,key=lambda a:full[a]['sum_success'])
        now=full[end]
        record={}
        for label,b in [('previous',best(1)),('distinct',best(4)),('adjacent',end-4)]:
            prev=full[b]
            net=now['sum_success']-prev['sum_success']
            pp=net/(4*1024)
            assert abs(pp-(now['mean']-prev['mean']))<1.e-10
            overlap=len(set(window(end))&set(window(b)))
            assert overlap==max(0,4-(end-b))
            record[label]=dict(start=prev['start'],end=prev['age'],overlap=overlap,mean=prev['mean'],
                               sum_success=prev['sum_success'],net=net,pp=pp,
                               single=np.percentile(sims[end]-sims[b],[2.5,97.5]).tolist())
        assert record['previous']['net']<=record['distinct']['net']<=record['adjacent']['net']
        rows[m]=dict(start=now['start'],end=now['age'],sum_success=now['sum_success'],mean=now['mean'],
                     comparisons=record)
    radius=float(np.percentile(np.max(errors,axis=0),95))
    for row in rows.values():
        for q in row['comparisons'].values():
            q['simultaneous']=[q['pp']-radius,q['pp']+radius]
    return dict(count=n,radius=radius,arms=rows)


def changes(indices,samples,contrasts):
    """Change in success gap over 4,000 updates with paired starts at both ages."""
    table={}
    errors=[]
    for x,y in PAIRS:
        end=min(max(indices[x]),max(indices[y]))
        for a in range(BASE+7,end+1):
            for suffix,base in [('level','four'),('mean','blocks')]:
                left=contrasts[f'{x}.{a}.{base}']
                right=contrasts[f'{y}.{a}.{base}']
                then=contrasts[f'{x}-{y}.{a-4}.{suffix}']
                now=contrasts[f'{x}-{y}.{a}.{suffix}']
                n=left['n']
                assert n==right['n']==then['n']==now['n']
                task=[i-j for i,j in zip(left['task'],right['task'],strict=True)]
                net=left['net']-right['net']
                assert net==sum(task)==now['net']-then['net']
                pp=net/(1024*n)
                assert abs(pp-now['pp']+then['pp'])<1.e-10
                def gap(b):
                    block=window(b) if n==4 else [b]
                    assert len(block)==n
                    f,g=([indices[m][z] for z in block] for m in (x,y))
                    return (samples[:,f]-samples[:,g]).mean(axis=1)
                z=gap(a)-gap(a-4)
                errors.append(abs(z-pp))
                table[f'{x}-{y}.{a}.{suffix}']=dict(age=a*1000,reference=(a-4)*1000,
                    n=n,net=net,pp=pp,task=task,safety=left['safety']-right['safety'],
                    timeout=left['timeout']-right['timeout'],single=np.percentile(z,[2.5,97.5]).tolist())
    assert len(table)==len(errors)>0
    radius=float(np.percentile(np.max(errors,axis=0),95))
    for r in table.values():
        assert r['net']+r['safety']+r['timeout']==0
        r['simultaneous']=[r['pp']-radius,r['pp']+radius]
    return dict(count=len(table),table=table,radius=radius)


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
    return dict(series=arm,contrasts=contrasts,radius=radius,comparisons=len(contrasts),
                peaks=peaks(arm,indices,samples),changes=changes(indices,samples,contrasts))


def components(indices,contrasts,per_task,safety):
    """Two additive views of gains over adjacent complete 4k windows, in 409,600-trial counts."""
    assert per_task.ndim==3 and per_task.shape[0]==5 and safety.shape==per_task.shape[1:]
    assert len(safety)>=100 and np.isfinite(per_task).all() and np.isfinite(safety).all()
    assert tuple(indices)==ARMS
    scale=N/100.
    success=per_task.mean(0)
    # Sign: a reduction in either type of failure is a positive contribution to successes.
    z=np.concatenate([per_task.transpose(1,2,0)/5.,-safety[...,None],
                      (success+safety)[...,None]],axis=2)*scale
    table={}
    maxima=np.zeros((2,len(safety)))
    for m,ix in indices.items():
        for a in range(BASE+7,max(ix)+1):
            key=f'{m}.{a}.blocks'
            c=contrasts[key]
            assert c['n']==4 and c['reference']==(a-4)*1000 and c['age']==a*1000
            count=c['task']+[-c['safety'],-c['timeout']]
            assert len(count)==7 and sum(count[:5])==sum(count[5:])==c['net']
            recent=[ix[k] for k in window(a)]
            prior=[ix[k] for k in window(a-4)]
            assert not set(recent)&set(prior) and len(prior)==len(recent)==4
            delta=z[:,recent].sum(1)-z[:,prior].sum(1)
            total=delta[:,:5].sum(1)
            assert np.allclose(total,delta[:,5:].sum(1),rtol=0,atol=1.e-8)
            assert np.allclose(np.percentile(total/(4*scale),[2.5,97.5]),c['single'],rtol=0,atol=1.e-9)
            err=np.abs(delta-count)
            for i,g in enumerate([err[:,:5],err[:,5:]]):
                maxima[i]=np.maximum(maxima[i],g.max(1))
            table[key]=dict(net=count,single=np.percentile(delta,[2.5,97.5],axis=0).T.tolist())
    assert table and set(table)=={k for k in contrasts if k.endswith('.blocks')}
    radii=np.percentile(maxima,95,axis=1)
    for row in table.values():
        row['simultaneous']=[[float(n-b),float(n+b)] for n,b in
                             zip(row['net'],np.repeat(radii,[5,2]),strict=True)]
    return dict(order=list(TASKS)+['fewer_safety','fewer_timeout'],count=[len(table)*k for k in [5,2]],
                radius=radii.tolist(),table=table)


def task_failures(indices,contrasts,detail,safety_counts,task_draws,safety_draws):
    """Split the net contribution of each task by failures avoided. Last row groups all except RJ45."""
    assert TASKS[-1]=='rj45' and safety_counts.shape==(5,task_draws.shape[-1])
    assert safety_draws.shape==task_draws.shape and safety_counts.dtype.kind in 'iu'
    assert np.isfinite(safety_draws).all() and np.all(safety_counts>=0) and np.all(safety_counts<=N//5)
    per_trial=N/500.
    error=np.zeros(task_draws.shape[1])
    table={}
    for m,ix in indices.items():
        for a in range(BASE+7,max(ix)+1):
            key=f'{m}.{a}.blocks'
            r=contrasts[key]
            recent=[ix[k] for k in window(a)]
            prior=[ix[k] for k in window(a-4)]
            def gain(x):
                return x[...,recent].sum(-1)-x[...,prior].sum(-1)
            net=np.asarray(r['task'])
            safe=-gain(safety_counts)
            both=np.stack([safe,net-safe],axis=-1)
            assert both.sum(0).tolist()==detail['table'][key]['net'][5:]
            def grouped(x):
                return np.concatenate([x,x[:-1].sum(0,keepdims=True)])
            both=grouped(both)
            saved=-per_trial*gain(safety_draws)
            sim=grouped(np.stack([saved,per_trial*gain(task_draws)-saved],axis=-1))
            assert sim.shape==(6,len(error),2)
            for data_j in [sim[:5].sum(0),(sim[-2]+sim[-1])]:
                assert np.allclose(np.percentile(data_j,[2.5,97.5],axis=0).T,
                                   detail['table'][key]['single'][5:],rtol=0,atol=1.e-8)
            err=np.max(np.abs(sim-both[:,None,:]),axis=(0,2))
            error=np.maximum(error,err)
            table[key]=dict(net=both.tolist(),single=np.percentile(sim,[2.5,97.5],axis=1).transpose(1,2,0).tolist())
    assert set(table)==set(detail['table'])
    return dict(tasks=[*TASKS,'other_four'],causes=['fewer_safety','fewer_timeout'],table=table,
                count=12*len(table),radius=float(np.percentile(error,95)))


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
    raw=np.stack(data,axis=-1)
    n=len(points)
    draws=draw_by_task(np.concatenate([raw==0,raw==1],axis=-1).astype(np.int8),slots,5000)
    task=draws[:,:,:n]
    stats=family(points,indices,task.mean(0))
    stats['components']=components(indices,stats['contrasts'],task,draws[:,:,n:].mean(0))
    stats['components']['cross']=task_failures(indices,stats['contrasts'],stats['components'],
                                               (raw==1).sum((0,2)),task,draws[:,:,n:])
    return dict(inputs=inputs,manifest=STAMP,tasks=list(TASKS),trials=N,bootstrap=5000,slots=37530,
                through=list(last),points=points,**stats)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),list(map(int,sys.argv[2:]))),indent=2,allow_nan=False))
