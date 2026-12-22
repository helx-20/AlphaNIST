"""Two-factor development contrasts and conditional proposal differences.

Replay each law on all four logged histories. Total variation lower-bounds
the probability of changing a slot in any coupling of two single draws.
It upper-bounds the mass difference for a fixed subset of slots.
"""
from pathlib import Path
from itertools import combinations
import json
import sys

import numpy as np
import torch

from five import TASKS
from online_starts import CAP,SPAN,HALF
from parallel_report import compact
from search_outcomes import read
from search_scoring import contrasts
from search_trial import Trial
from slot_prior import reference
from state_risk import digest,load
from target_reset import probabilities

INPUT={'historyScreen':'95a9634f243eaa06f80f9cdbc1dc30f9c52da1deb1bb4998a57ca5c0fd73a1be',
       'priorStudy':'306ebcc72a6579632da1aa57a4a7a8ace9ab33183c1619b1a4e1a0199d2f33d5'}
ARMS=('history','cell','variance','cellvar')
PAIRS=tuple(combinations(ARMS,2))


def effects(ys,slots,reps=5000):
    assert set(ys)==set(ARMS) and slots.shape==(5,4096)
    assert all(y.shape==slots.shape and np.isin(y,[0,1]).all() for y in ys.values())
    values={k:v.astype(np.int8) for k,v in ys.items()}
    d={b+'_minus_'+a:values[b]-values[a] for a,b in PAIRS}
    d['interaction']=d['cellvar_minus_cell']-d['variance_minus_history']
    assert np.array_equal(d['interaction'],d['cellvar_minus_variance']-d['cell_minus_history'])
    # A signed interaction ranges from -2 to +2 per evaluation lane.
    scale=np.array([1]*len(PAIRS)+[2])
    paired=contrasts((np.stack(list(d.values()),axis=-1)/scale)[None],
                     slots[None],list(d),reps)
    for (name,z),s in zip(d.items(),scale.tolist(),strict=True):
        item=paired[name]
        for v in item.values():
            v['pp']*=s
            v['interval']=[i*s for i in v['interval']]
        item.update(net=int(z.sum()),net_by_task=z.sum(1).tolist())
        if s==1:
            item.update(won=int((z==1).sum()),lost=int((z==-1).sum()))
        assert abs(item['macro']['pp']-100*z.mean())<1e-12
    return paired


def coupled_switch(a,b):
    """Shared uniform value applied to two CDFs in the same slot order."""
    assert a.shape==b.shape and a.ndim==1
    for x in (a,b):
        assert np.all(x>0) and abs(x.sum()-1)<1e-10
    upper=np.stack((a,b)).cumsum(1)
    upper[:,-1]=1.
    lower=np.r_[0.,upper.max(0)[:-1]]
    keep=np.maximum(0.,upper.min(0)-lower).sum()
    return float(np.clip(1.-keep,0.,1.))


def distance(laws,known,order):
    assert set(laws)==set(ARMS)
    n,bad=known.T
    assert np.array_equal(np.sort(order),np.arange(len(n)))
    assert (n>=bad).all() and (bad>=0).all()
    hard=(n>=32)&(n==bad)
    for law in laws.values():
        assert law.shape==n.shape and np.min(law)>0 and abs(law.sum()-1)<1e-10
    values={}
    for a,b in PAIRS:
        delta=laws[b]-laws[a]
        tv=.5*abs(delta).sum()
        removed=np.maximum(-delta,0.)
        np.testing.assert_allclose(tv,removed.sum(),rtol=1e-10,atol=1e-14)
        switch=coupled_switch(laws[a][order],laws[b][order])
        assert tv<=switch+1e-12
        values[b+'_minus_'+a]=np.array([tv,removed[hard].sum(),delta[hard].sum(),switch])
    return values


def issue_draws(log,order,counts):
    """Reconstruct each rank's actual reset sequence by issue number."""
    cdf=log['cdf'].numpy()
    n=log['total']
    u=log['uniforms'].numpy()
    assert u.shape==(n,) and np.all((u>=0)&(u<1))
    expected=log['laws'].numpy()[:,order].cumsum(1)
    expected[:,-1]=1.
    np.testing.assert_allclose(cdf,expected,rtol=0,atol=1e-12)
    assert np.all(cdf[:,-1]==1) and np.all(cdf[:,1:]>cdf[:,:-1])
    draws=np.empty(n,dtype=np.int32)
    for i,(a,b) in enumerate(zip(np.r_[0,counts.cumsum()[:-1]],counts.cumsum(),strict=True)):
        draws[a:b]=order[np.searchsorted(cdf[i],u[a:b],side='right')]
    ids=log['rows'][:,6].numpy()
    assert np.all((ids>=0)&(ids<n)) and np.all(np.bincount(ids,minlength=n)==1)
    np.testing.assert_array_equal(draws[ids],log['rows'][:,2].numpy())
    return u,draws,int(counts[0])


def observed(left,right,cells):
    u,x,s=left
    v,y,t=right
    stop=min(len(x),len(y))
    start=max(s,t)
    assert 0<=start<stop and np.array_equal(u[:stop],v[:stop])
    a,b=x[start:stop],y[start:stop]
    return dict(first_ticket=start,end_exclusive=stop,draws=stop-start,
                same_slot=int((a==b).sum()),same_cell=int((cells[a]==cells[b]).sum()),
                same_task=int((cells[a]%5==cells[b]%5).sum()))


def worker(method,cells,log):
    cuts=np.asarray(log['boundaries'])
    assert log.get('proposal','history')==method and log.get('half',HALF)==HALF
    assert log.get('mix',.5)==.5
    assert np.array_equal(cuts,np.r_[0,SPAN*np.arange(1,20)+CAP])
    time,_,slot,length,result,bits,_=log['rows'].numpy().T
    start=time-length
    assert (start>=0).all() and np.count_nonzero(result==0)==4096
    versions=np.searchsorted(cuts,start,side='right')-1
    counts=np.bincount(versions)
    assert counts.sum()==log['total'] and (counts>0).all()
    assert np.array_equal(counts.cumsum(),np.asarray(log['limits'])[-len(counts):])
    logged=log['laws'].numpy()
    order=np.argsort(cells.numpy()%5,kind='stable')
    actual=issue_draws(log,order,counts)
    p=probabilities(cells)[0].numpy()
    np.testing.assert_array_equal((p[slot]/logged[versions,slot]).astype(np.float32),
                                  bits.view(np.float32))
    h=np.zeros((len(cells),3))
    seen=np.zeros((len(cells),2),dtype=np.int64)
    stats={}
    for j,tick in enumerate(cuts):
        if j:
            mask=(start>=(j-1)*SPAN)&(start<j*SPAN)
            assert mask.any() and (time[mask]<tick).all() and (result[mask]>0).all()
            closed=np.stack([np.bincount(slot[mask],v[mask],minlength=len(h))
                             for v in (length,result>0,result>=2)],1)
            h*=2**(-SPAN/HALF)
            h+=closed
            seen+=closed[:,1:].astype(np.int64)
        laws={name:reference(cells.numpy(),h,name) for name in ARMS}
        np.testing.assert_allclose(laws[method],logged[j],atol=1e-15,rtol=1e-12)
        for key,x in distance(laws,seen,order).items():
            stats.setdefault(key,[]).append(x.tolist())
    return dict(draws=counts.tolist(),windows=stats),actual


def summarize(workers):
    totals={}
    weights=np.concatenate([v['draws'] for v in workers])
    for a,b in PAIRS:
        key=b+'_minus_'+a
        rows=np.concatenate([v['windows'][key] for v in workers])
        tv,mass,net,switch=np.average(rows,axis=0,weights=weights)
        after=np.concatenate([v['windows'][key][1:] for v in workers])
        totals[key]=dict(tv=tv,removed_from_all_failed=mass,net_to_all_failed=net,
                         max_tv=float(rows[:,0].max()),common_uniform_switch=switch,
                         mean_refresh_tv=after[:,0].mean(),mean_refresh_switch=after[:,3].mean())
    return dict(draws=int(weights.sum()),comparisons=totals)


def run(root):
    reports={}
    for key,stamp in INPUT.items():
        f=Path(__file__).with_name(key+'.json')
        assert digest(f)==stamp
        reports[key]=json.loads(f.read_bytes())
    old,new=reports.values()
    assert new['baseline']==INPUT['historyScreen']
    assert new['training']['ordinary']==compact(old['training']['ordinary'])
    control=new['training']['ordinary']
    slots=None
    ys={}
    rows={}
    issued={}
    for name in ARMS:
        t=Trial(name,66,1000)
        folder=t.folder(root/'target20')
        path=Path(t.stem+'.json')
        study=old if name=='history' else new
        data=study['evaluation']
        assert data['initial']==old['evaluation']['initial']
        assert data['seed']==8741 and data['bank']==old['evaluation']['bank']
        train=json.loads(path.read_bytes())
        if name=='history':
            assert train==old['training'][name]
        else:
            assert digest(path)==new['reports'][name] and compact(train)==new['training'][name]
        assert compact(train)['ranks']==control['ranks']
        assert train['initial_lr']==control['initial_lr'] and train['updates']==1000
        assert train['model']['sha']==data['models'][name]['sha']
        y,_,ids=read(root/'validation8741',t.stem+'-54000',data,name)
        if slots is None:
            slots=ids
        assert np.array_equal(slots,ids)
        ys[name]=(y==0)
        agents=[]
        for k,r in zip(t.seeds,train['ranks'],strict=True):
            f=folder/f'control-{k}.pt'
            assert digest(f)==r['record']
            d=load(f)
            assert d['seed']==k and d['bank']==r['bank'] and d['ticks']==32000
            cells=d['slots']['cells']
            v,actual=worker(name,cells,d['draw_summary'])
            issued.setdefault(k,[cells.numpy(),{}])
            np.testing.assert_array_equal(issued[k][0],cells.numpy())
            issued[k][1][name]=actual
            agents.append(dict(source=r['record'],seed=k,**v))
        aggregate=summarize(agents)
        assert aggregate['draws']==train['total']['done']+8192
        rows[name]=dict(source=digest(path),workers=agents,**aggregate)
    sequence={b+'_minus_'+a:[dict(seed=k,**observed(data[a],data[b],cells))
                             for k,(cells,data) in issued.items()] for a,b in PAIRS}
    return dict(inputs=INPUT,diagnostic_only=True,issue_order=sequence,tasks=list(TASKS),arms=list(ARMS),
                net_vs_ordinary={k:int(v.sum())-20240 for k,v in ys.items()},
                contrasts=effects(ys,slots),histories=rows,
                window_columns=['tv','removed_from_all_failed','net_to_all_failed','common_uniform_switch'])


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
