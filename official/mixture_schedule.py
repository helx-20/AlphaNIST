"""Offline comparison of three-stage mixtures. No choice of training arm or test input."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from uniform_strength import measure,mix,scale
from uniform_strength_note import verify

METHOD='flowplain'
STEM='SearchFlowplainS66U5000'
N=262144
WINDOW_STEPS=1000*32*8192
AGES=(('55','56'),('57','58'),('59',))
NAMES={'uniform':'全库均匀','half':'原 50%','quarter':'固定 25%','staged':'分段提高'}
PLANS={'uniform':(0,0,0),'half':(4,4,4),'quarter':(2,2,2),'staged':(1,2,4)}
TITLES=('大齿轮','16 mm 销','12 mm 销','8 mm 杆','RJ45')


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def observed(d):
    counts=[]
    for seed,x in zip((66,67),d['ranks'],strict=True):
        z=x['stage_draws']
        assert seed==x['seed'] and len(z)==3 and min(z)>0
        assert x['versions']==[z[0],sum(z[:2])] and sum(z)==x['total_draws']
        counts.append(z)
    n=np.sum(counts,axis=0)
    assert n.sum()==d['total']['completed']+8192 and sum(d['total']['draws'])==n.sum()
    return n


def difference(q,u):
    return float(np.abs(q-u).sum()/2)


def schedule(tables,tasks,plan,grid,actual):
    """Normalize each of the five 1k windows to the same number of simulator steps."""
    assert tables.shape==(3,len(tasks)) and len(plan)==len(AGES)
    assert tuple(plan) in PLANS.values() and len(actual)==3 and min(actual)>0
    assert sorted(np.unique(tasks))==list(range(5))
    uniform=np.full(len(tasks),1./len(tasks))
    target=.2/np.bincount(tasks)[tasks]
    sections=[]
    mixed=[]
    for j,(ages,h) in enumerate(zip(AGES,plan,strict=True)):
        q=mix(tables[j],h)
        mass=h/8
        risk=2*tables[j]-uniform
        assert np.all(risk>=0)
        np.testing.assert_allclose(q,(1-mass)*uniform+mass*risk,rtol=1.e-14,atol=0.)
        tv=difference(q,uniform)
        assert abs(tv-(2*mass)*difference(tables[j],uniform))<1.e-12
        shares=np.bincount(tasks,weights=q,minlength=5)
        peak=float((target/q).max())
        assert abs(sum(shares)-1)<1.e-10 and peak<2.1
        moments=[]
        for age in ages:
            raw=grid[age][METHOD][h]
            assert abs(raw['max_ratio']-peak)<1.e-10
            moments.append(scale(np.asarray(raw['totals']),WINDOW_STEPS))
        block=measure(np.sum(moments,axis=0),peak)
        row=dict(age=list(ages),mass=mass,table=sha256(q.astype('<f8').tobytes()).hexdigest(),
                 tv=tv,task=shares.tolist(),budget=block)
        if j:
            row['from_previous']=difference(q,mixed[-1])
        sections.append(row)
        mixed.append(q)
    n=[item['budget']['totals'][0] for item in sections]
    steps=[item['budget']['totals'][3] for item in sections]
    fractions=[item['mass'] for item in sections]
    prob=np.average(np.stack(mixed),axis=0,weights=n)
    tv=float(np.average([item['tv'] for item in sections],weights=n))
    pooled=difference(prob,uniform)
    assert pooled<=tv+1.e-12
    totals=np.sum([item['budget']['totals'] for item in sections],axis=0)
    overall=measure(totals,max(item['budget']['max_ratio'] for item in sections))
    assert abs(totals[3]/WINDOW_STEPS-5)<1.e-10
    weights=np.bincount(tasks,weights=prob,minlength=5)
    np.testing.assert_allclose(weights,np.average([x['task'] for x in sections],axis=0,weights=n),rtol=1.e-11)
    return dict(segments=sections,per_step=float(np.average(fractions,weights=steps)),
                donor_counts=float(np.average(fractions,weights=actual)),per_draw=float(np.average(fractions,weights=n)),
                weighted_tv=tv,pooled_tv=pooled,task=weights.tolist(),budget=overall)


def check(d):
    assert tuple(d['plans'])==tuple(PLANS)
    settings=d['plans']
    assert len(d['stage_draws'])==3 and min(d['stage_draws'])>0
    for k,z in settings.items():
        a=z['segments']
        masses=[v['mass'] for v in a]
        assert masses==[n/8 for n in PLANS[k]]
        assert abs(z['per_step']-np.average(masses,weights=[2,2,1]))<1.e-12
        assert abs(z['donor_counts']-np.average(masses,weights=d['stage_draws']))<1.e-12
        weights=[v['budget']['totals'][0] for v in a]
        assert abs(z['per_draw']-np.average(masses,weights=weights))<1.e-12
        assert abs(z['weighted_tv']-np.average([v['tv'] for v in a],weights=weights))<1.e-12
        assert 0<=z['pooled_tv']<=z['weighted_tv']+1.e-12
        for v,ages in zip(a,AGES,strict=True):
            assert v['age']==list(ages) and abs(sum(v['task'])-1)<1.e-10
            assert abs(v['budget']['totals'][3]-len(ages)*WINDOW_STEPS)<1.e-4
            assert v['budget']==measure(np.asarray(v['budget']['totals']),v['budget']['max_ratio'])
        overall=measure(np.sum([v['budget']['totals'] for v in a],axis=0),max(v['budget']['max_ratio'] for v in a))
        assert z['budget']==overall
        np.testing.assert_allclose(z['task'],np.average([v['task'] for v in a],axis=0,weights=weights),atol=1.e-10,rtol=0)
    same=settings['staged']['segments']
    for j,k in ((1,'quarter'),(2,'half')):
        reference=settings[k]['segments'][j]
        assert all(v==reference[key] for key,v in same[j].items() if key!='from_previous')
    assert settings['uniform']['weighted_tv']==0
    for a,b in zip(settings['quarter']['segments'],settings['half']['segments'],strict=True):
        assert abs(2*a['tv']-b['tv'])<1.e-12


def run(folder,base):
    import torch
    from uniform_transfer import inputs,law
    torch.set_num_threads(2)
    grid=verify(base)
    t=base/'uniformTransfer63.json'
    f=base/(STEM+'.json')
    data=json.loads(t.read_bytes())
    assert digest(f)==digest(folder/f.name)==data['sources'][METHOD]
    src=json.loads(f.read_bytes())
    assert src['updates']==5000 and src['stem']==STEM and src['arm']=='control' and not src['solver_faults']
    counts=observed(src)
    task,_,p,q=inputs(folder)
    assert task.shape==(N,)
    tables=None
    for r in src['ranks']:
        seed=r['seed']
        path=folder/'target20'/'search'/STEM/f'control-{seed}.pt'
        edges,rows,offsets,u=law(path,r['record'],seed,METHOD,5000,q)
        assert offsets==[0,*r['versions']] and len(u)==sum(r['stage_draws'])
        if tables is not None:
            assert np.array_equal(rows,tables)
        tables=rows
    assert edges==[64000,128000]
    for j,ages in enumerate(AGES):
        for age in ages:
            win=data['windows'][age]
            assert all(block['versions'][METHOD]==j for block in win['periods'])
    plans={k:schedule(tables,task,v,grid,counts) for k,v in PLANS.items()}
    out=dict(anchors={p.name:digest(p) for p in [t,f,base/'uniformStrength63.json',base/'uniformBudget63.json']},
             stage_draws=counts.tolist(),plans=plans)
    check(out)
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
