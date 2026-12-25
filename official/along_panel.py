"""Budget-matched checkpoint pairs from the GP72 training family."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from common_outcomes import analyze
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from grow_progress import same
from long_panel import indicators
from quad_report import pair
from replica_metric import check_slots
from state_risk import digest
import steady_source,renew_source,quad_source,price_source


def control(a):
    assert type(a) is int and 72<a<=80
    k=72 if a<=76 else 76
    return steady_source.key(k,'plain',a)


def plan(kind):
    if kind=='equal':
        return [(quad_source.key(72,'quad',a),control(72+(a-72)*2)) for a in range(73,77)]
    assert kind=='price'
    return [(renew_source.key(72,'price',76),control(76))]+[
        (price_source.key(76,'price',a),control(a)) for a in range(77,81)]


def source(n):
    if n.startswith('s'):
        return steady_source
    if n.startswith('n76quad'):
        return quad_source
    if n=='n76price76':
        return renew_source
    assert n.startswith('n80price')
    return price_source


def report(n):
    k,m,a=source(n).parse(n)
    return Path(f'steady{k+4}plain{a}.json' if m=='plain' else f'renew{m}{a}.json')


def check(train,kind,pairs):
    assert len(train)==len(set(x['sha'] for x in train.values()))==2*len(pairs)
    for j,(x,y) in enumerate(pairs):
        a,b=train[x],train[y]
        for n,t in [(x,a),(y,b)]:
            k,m,age=source(n).parse(n)
            u=(age-k)*1000
            assert t['age']==age*1000 and t['entropy_on']==u and t['entropy_off']==0
            assert [z['at'] for z in t['changes']]==[v for v in (64000,128000) if v<=32*u]
            assert len(t['first'])==len(t['initial'])==(4 if m=='quad' else 2)
        if kind=='equal':
            assert a['quad']['steps']==(a['age']-72000)*524288==(b['age']-72000)*262144
            assert a['parent']==train[pairs[0][0]]['parent']
            if b['age']<=76000:
                assert a['parent']==b['parent'] and a['first'][:2]==b['first'] and a['initial'][:2]==b['initial']
            else:
                assert b['parent']==train[control(76)]['sha']
        else:
            assert a['age']==b['age'] and a['rule']=='price' and a['limit']==20
            for k in ('fit','center'):
                assert a[k]==train['n76price76'][k]
            if not j:
                assert a['parent']==b['parent'] and a['first']==b['first'] and a['initial']==b['initial']
            else:
                for i,t in enumerate((a,b)):
                    assert t['parent']==train[pairs[0][i]]['sha']
                    for k in ('parent','receipt','initial','first','pilot'):
                        assert t[k]==train[pairs[1][i]][k]
                assert a['parent']!=b['parent']
                assert [u[0] for u in a['first']]==[u[0] for u in b['first']]


def collect(root,kind,pairs,skip=()):
    names=[n for row in pairs for n in row]
    src={n:source(n).source(root,n) for n in names}
    train={n:t for n,(_,t) in src.items()}
    check(train,kind,pairs)
    models={n:(n,p) for n,(p,_) in src.items()}
    results={n:[] for n in names}
    records=[]
    slots=[]
    for i,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for n in names:
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',n,seed,row,src[n][0],train[n]['log'],folder)
            assert logs[n]['gpu']==source(n).device(n,seed)==(0,0,1,0,1)[i]
            results[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',kind=kind,order=names,tasks=list(TASKS),trials=102400,
           slots=37530,manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(d)
    docs={}
    for n in names:
        if n not in skip:
            path=report(n)
            same(d,json.loads(path.read_bytes()),[n])
            docs[path.name]=digest(path)
    d['inputs']=docs
    panel={n:indicators(*np.stack(v,axis=1)) for n,v in results.items()}
    slots=np.stack(slots)
    check_slots(slots)
    for n,z in panel.items():
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==d['totals'][n][col]
    d['pairs']={x:dict(control=y,**pair(panel[x],panel[y])) for x,y in pairs}
    return d,panel,slots


def design(kind):
    pairs=plan(kind)
    rows={x:({x:1,y:-1},1) for x,y in pairs}
    def add(key,coeff,div):
        w={n:c*s for c,(x,y) in zip(coeff,pairs,strict=True) if c for n,s in [(x,1),(y,-1)]}
        assert sum(w.values())==0 and div>0
        rows[key]=(w,div)
    if kind=='equal':
        add('before',[1,1,0,0],2)
        add('after',[0,0,1,1],2)
        add('mean',[1]*4,4)
        add('shift',[-1,-1,1,1],2)
    else:
        add('mean',[0,1,1,1,1],4)
        for i,k in enumerate(['fork_change','control_change']):
            rows[k]=({pairs[-1][i]:1,pairs[0][i]:-1},1)
        add('shift',[-1,0,0,0,1],1)
        add('slope',[-2,-1,0,1,2],10)
    return rows


def metrics(panel,slots,kind,reps):
    rules=design(kind)
    # Use unscaled integer contrasts throughout resampling. A positive divisor
    # changes neither studentization nor the critical quantile.
    r=analyze(panel,slots,{k:v for k,(v,_) in rules.items()},reps)
    out={}
    for k,(w,div) in rules.items():
        z=r['contrasts'][k]['clean']
        out[k]=dict(divisor=div,numerator=w,**{h:(np.asarray(z[h])/div).tolist()
                                             for h in ('pp','se','joint','single')})
        assert abs(out[k]['pp']-z['net']*100/(div*slots.size))<1.e-9
    r.pop('contrasts')
    r['stats']=out
    positive=lambda k:out[k]['joint'][0]>0
    if kind=='equal':
        r['later_positive']=positive('after')
    else:
        r['mean_positive']=positive('mean')
        r['widening']=all(positive(k) for k in ('mean','slope','shift'))
    return r


def run(root,kind,stage):
    pairs=plan(kind)
    if stage=='all':
        d,panel,slots=collect(root,kind,pairs)
        d['simultaneous']=metrics(panel,slots,kind,5000)
        return d
    if stage=='known':
        return collect(root,kind,pairs[:2 if kind=='equal' else 1])[0]
    assert kind=='price' and stage in ('77','78','79','80')
    p=pairs[int(stage)-76]
    # Only this pair and the common 76k transition are needed for a point report.
    return collect(root,kind,[pairs[0],p],skip=[p[0]])[0]


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],sys.argv[3]),allow_nan=False,indent=2))
