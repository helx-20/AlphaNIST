"""Separate a change in training time from a change in the distribution over initial slots."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from global_prior import risk,smooth
from global_transfer import stream
from pool_catalog import SEEDS,WIDTH
from pool_evidence import inputs
from pool_forecast import cohort,durations,forecast,priors,proposal,summarize
from pool_publish import source,trace,BANK,OFFICIAL
from state_risk import digest,load


def accuracy(rates,counts,weights):
    n,s,t,_=counts
    bad=s+t
    total=weights@n
    weighted=weights*n
    assert total>0
    obs=(bad@weights)/total
    return dict(observed=float(obs),predicted=float(weighted@rates/total),
                brier=float(weights@(rates**2*(n-bad)+(1.-rates)**2*bad)/total))


def sample(root,ref,method):
    assert method in ('poolplain','flowplain')
    raw,model=source(method,55000)
    info=trace(raw,method,55000)
    assert not info['refresh'] and info['parent']==OFFICIAL
    folder=root/'target20'/'search'/info['stem']
    a=[]
    b=[]
    totals=[]
    receipts=[]
    for j,s in enumerate(SEEDS):
        path=folder/f'first-block-{s}.pt'
        (clock,slot,cls),count,summary=stream(path,s,32000,ref)
        totals.append(count)
        receipts.append(summary)
        draws=load(path)['draws']
        if method=='flowplain':
            assert draws['after']==draws['reset_offset']==[]
            assert draws['versions'].shape==(1,len(ref[0]))
            assert np.array_equal(draws['versions'][0].numpy(),ref[3])
        t=durations(draws,clock,j)
        birth=clock//(2*WIDTH)
        early,late=cohort(birth,32000)
        assert np.all(birth[early]+t[early]<=16000) and np.all(birth[late]+t[late]<=32000)
        for out,mask in [(a,early),(b,late)]:
            out.append(summarize(slot,cls,t,mask,len(ref[0])))
    _,d,c,s,_=np.array(info['training']).T
    assert np.array_equal(np.sum(totals,axis=0),np.stack((d,d-c,s),1))
    data=dict(parent=OFFICIAL,bank=BANK,log=info['log'],model=digest(model),sources=receipts)
    return data,np.sum(a,axis=0),np.sum(b,axis=0),b


def compare(a,b,ranks,ref):
    tasks,original,p,q=ref
    n,s,t,_=a
    base,one,scale=priors(n,s+t,original)
    weights={'as_drawn':np.ones_like(p),'equal_slots':1./(len(p)*q),'equal_tasks':p/q}
    data={'cohorts':{},'fit_scale':scale,'methods':{}}
    for name,w in weights.items():
        data['cohorts'][name]={stage:dict(original=accuracy(original,d,w),scaled=accuracy(base,d,w))
                               for stage,d in [('earlier',a),('later',b)]}
    assert abs(data['cohorts']['as_drawn']['earlier']['scaled']['observed']-
               data['cohorts']['as_drawn']['earlier']['scaled']['predicted'])<1.e-12
    post={}
    for name,w in weights.items():
        if name=='as_drawn':
            continue
        post[name],_=risk(original,n,s+t,n*w,(s+t)*w)
    for name,v in [('scaled_history',one),*post.items()]:
        adj=smooth(v)
        m=proposal(adj)
        projected=forecast(b,adj,p,q,m,tasks)
        checks=[]
        for held in ranks:
            vals=[]
            for z in [np.ones_like(v),original,adj]:
                u=forecast(held,z,p,q,proposal(z),tasks)
                vals.append(dict(raw=u['raw_per_10k'],effective=u['effective_failures_per_10k']))
            checks.append(vals)
        data['methods'][name]=dict(held=accuracy(v,b,p/q),forecast=projected,by_worker=checks)
    x,y=[proposal(smooth(z)) for z in post.values()]
    data['distance']=float(.5*np.abs(x-y).sum())
    return data


def details(raw,model,a,b,ref,summary):
    """Report the standard deviation logged after each PPO update, including all eight outputs."""
    import re
    from fixed_five import TASKS
    lines=raw.decode().splitlines()
    steps=[int(m[1]) for x in lines if (m:=re.search(r'Learning iteration (\d+)/59001',x))]
    sigma=np.array([float(x.split()[-1]) for x in lines if x.strip().startswith('Mean policy std:')])
    assert len(steps)==len(sigma)>=1000 and steps==list(range(54001,54001+len(steps)))
    assert np.isfinite(sigma).all() and sigma.min()>0
    checkpoints={}
    for f in [Path(Path('base63.path').read_text().strip()),*(model.with_name(f'model_{it}.pt') for it in range(54200,55001,200))]:
        d=load(f)
        it=d['iter']
        assert f.name==f'model_{it}.pt'
        v=d['actor_state_dict']['distribution.std_param'].flatten().double()
        assert v.shape==(8,) and torch.isfinite(v).all() and v.min()>0
        if it>54000:
            assert abs(float(v.mean())-sigma[it-54001])<.0001
            assert any(x.startswith('VERIFIED '+str(f)+' ') for x in lines)
        checkpoints[it]=dict(std=v.tolist(),mean=float(v.mean()),sha=digest(f))
    tasks,_,p,q=ref
    w=p/q
    halves={}
    for j,(key,data) in enumerate([('earlier',a),('later',b)]):
        v=sigma[500*j:500*(j+1)]
        n,s,t,duration=data
        def by_task(arr):
            return np.bincount(tasks,weights=arr*w,minlength=5)
        mass=by_task(n)
        safety=by_task(s)
        late=by_task(t)
        assert (mass>0).all()
        assert abs((safety+late).sum()/mass.sum()-summary[key]['original']['observed'])<1.e-12
        halves[key]=dict(n=int(n.sum()),mean_std=float(v.mean()),last_std=float(v[-1]),
                         mean_length=float((w@duration)/mass.sum()),mass=mass.tolist(),
                         safety_rate=(safety/mass).tolist(),timeout_rate=(late/mass).tolist(),
                         safety_contribution=(safety/mass.sum()).tolist(),
                         timeout_contribution=(late/mass.sum()).tolist(),
                         safety=float(safety.sum()/mass.sum()),timeout=float(late.sum()/mass.sum()))
    return dict(tasks=list(TASKS),halves=halves,checkpoints=checkpoints)


def run(root,methods):
    ref=inputs(root)
    panels={}
    anchor=Path('priorForecast63.json')
    prev=json.loads(anchor.read_bytes())
    for name in methods:
        desc,a,b,ranks=sample(root,ref,name)
        panel=compare(a,b,ranks,ref)
        if name=='poolplain':
            assert json.loads(Path('rank63u5000r0.json').read_bytes())['files']==desc['sources']
            d=panel['methods']['equal_slots']
            assert d['forecast']==prev['candidates']['band_history_root']
            for k in ('predicted','observed','brier'):
                assert abs(d['held'][k]-prev['calibration'][k])<1.e-12
        raw,model=source(name,55000)
        info=details(raw,model,a,b,ref,panel['cohorts']['equal_tasks'])
        panels[name]=dict(training=desc,details=info,**panel)
    return dict(prior=digest(anchor),worker_order=list(SEEDS),proposal_order=['uniform','linear','sqrt_history'],
                training_births=[0,15650],later_births=[16000,31650],panels=panels)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('single','both')
    torch.set_num_threads(2)
    methods=['poolplain'] if sys.argv[2]=='single' else ['poolplain','flowplain']
    print(json.dumps(run(Path(sys.argv[1]),methods),indent=2,allow_nan=False))
