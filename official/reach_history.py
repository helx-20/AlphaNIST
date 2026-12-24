"""One joint bootstrap for all pairwise differences among observed matched cooldowns."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from five_banks import OFFICIAL
from fixed_five import STAMP,SEEDS,TASKS,verify
from history_window import N,SNAP,file
from rank_sensitivity import draw
from replica_metric import check_slots
from search_scoring import batch
from slowdown import outcomes
from training_history import trials,read

ARMS=('plain','tree')


def schedule(last):
    assert type(last) is int and (last==65 or (last>=69 and (last-69)%4==0))
    return [59,65,*range(69,last+1,4)]


def source(m,end,pre):
    assert m in ARMS and (end==59 or end==65 or end>=69 and (end-69)%4==0)
    t=end-int(pre)
    if end==59:
        return 'catalog'+str(t),'flow'+m+str(t)
    if end==65:
        return 'grow'+str(t),'grow'+m+str(t)
    if end==69:
        v='more'+m+str(t)
        return 'long69'+v,v
    return f'reach{end}{m}{t}',f'r{end}{m}{t}'


def extract(root,m,end,parent,alignment,inputs):
    records={}
    for pre in (True,False):
        f,name=source(m,end,pre)
        report,h=file(f)
        assert inputs.setdefault(f,h)==h
        verify(report)
        age=end-int(pre)
        assert report['machine']=='original' and name in report['order']
        t=report['training'][name]
        a=report['totals'][name]
        assert t['sha']==a['sha'] and t['parent']==parent and t['age']==age*1000
        assert t['entropy_on']==(6000 if end==65 else 4000) and t['entropy_off']==(0 if pre else 1000)
        records[pre]=a['sha']
    assert len(set(records.values()))==2
    slots=[]
    batch_out=[]
    for seed,row in zip(SEEDS,report['records'],strict=True):
        path=root/'fiveBanks'/str(seed)/(name+'.json')
        x=trials(path,seed,end)
        assert row['seed']==seed and x['record']==row['models'][name]['record']
        assert x['model']==t['sha'] and x['alignment']==alignment[str(seed)]
        items,sha=read(path)
        assert sha==x['record']
        r=items['trials']
        y,_=outcomes(np.array([z['outcome'] for z in r]),np.array([z['length'] for z in r]))
        batch_out.append(batch(y))
        slots.append(batch([z['slots'] for z in r]))
    p=np.stack(batch_out)
    slots=np.stack(slots)
    check_slots(slots)
    assert p.shape==slots.shape==(5,5,4096)
    assert np.isin(p,[0,1,2]).all()
    for i,field in enumerate(('by_task','safety','timeout')):
        assert (p==i).sum((0,2)).tolist()==a[field]
    assert a['success']==int((p==0).sum())
    return dict(key=name,method=m,age=end*1000,sha=t['sha'],before=records[True],parent=parent,
                success=a['success'],safety=sum(a['safety']),timeout=sum(a['timeout']),by_task=a['by_task']),p,slots


def analyze(items,sim):
    n=len(items)
    assert n>=2 and sim.ndim==2 and sim.shape[1]==n and np.isfinite(sim).all()
    assert len(set(x['key'] for x in items))==n
    obs=np.array([x['success']/1024 for x in items])
    centered=sim-obs
    # max_{i<j} |e_i-e_j| is exactly the range of the centered bootstrap errors.
    radius=float(np.percentile(np.ptp(centered,axis=1),95))
    pairs={}
    for j,i in combinations(range(n),2):
        a,b=items[i],items[j]
        name=a['key']+'-'+b['key']
        pp=float(obs[i]-obs[j])
        net=a['success']-b['success']
        assert abs(pp-net/1024)<1e-11
        pairs[name]=dict(net=net,pp=pp,single=np.percentile(sim[:,i]-sim[:,j],[2.5,97.5]).tolist(),
                         simultaneous=[pp-radius,pp+radius],safety=a['safety']-b['safety'],
                         timeout=a['timeout']-b['timeout'])
        assert net+pairs[name]['safety']+pairs[name]['timeout']==0
    anchors={}
    for m in ARMS:
        rows=[v for v in items if v['method']==m]
        assert [x['age'] for x in rows]==[a*1000 for a in schedule(rows[-1]['age']//1000)]
        for pos,v in enumerate(rows[1:],1):
            best=max(rows[:pos],key=lambda a:a['success'])
            anchors[v['key']]=dict(previous=rows[pos-1]['key'],best=best['key'])
    return dict(contrasts=pairs,anchors=anchors,radius=radius,comparisons=n*(n-1)//2)


def run(root,last_plain,last_tree):
    d,h=file('trainingHistory72')
    assert h==SNAP and d['manifest']==STAMP
    inputs={'trainingHistory72':h}
    data=[]
    items=[]
    slot=None
    seen=set()
    for m,last in zip(ARMS,(last_plain,last_tree),strict=True):
        parent=OFFICIAL
        for a in schedule(last):
            v,y,where=extract(root,m,a,parent,d['alignment'],inputs)
            if slot is None:
                slot=where
            assert np.array_equal(slot,where) and not seen.intersection([v['sha'],v['before']])
            seen.update([v['sha'],v['before']])
            items.append(v)
            data.append(y==0)
            parent=v['before']
    samples=draw(np.stack(data,axis=-1).astype(np.int8),slot,5000)
    return dict(inputs=inputs,manifest=STAMP,tasks=list(TASKS),slots=37530,trials=N,bootstrap=5000,
                rows=items,**analyze(items,samples))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),*map(int,sys.argv[2:])),indent=2,allow_nan=False))
