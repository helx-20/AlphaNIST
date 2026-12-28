"""Natural uses of saved starts. Reconstruct the available state before the coin flip."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from dense_exposure import ARMS,PARENT,BANK,WIDTH,checked,earlier,failed_rows,digest


def eligible(reset,row,label,width,ticks,tasks,seed,timeline=None):
    """Slot and time form a lexicographic event key. At reset r, only e<=r-2 may be used."""
    assert 350<ticks and len(label)==len(reset)-width and label.shape[1]==2
    slot=reset[:,1].astype(np.int64)
    when=reset[:,0].astype(np.int64)//width
    assert np.array_equal(reset[:width,0],np.arange(width))
    assert when[width:].min()>=1 and when[-1]<=ticks and not (np.diff(when)<0).any()
    assert (slot>=0).all() and (slot<len(tasks)).all()
    offset=np.r_[np.zeros(width,np.int64),label[:,1]]
    source=np.r_[np.full(width,-1,np.int64),label[:,0]]
    d=failed_rows(row,reset,offset,nslot=len(tasks),width=width)
    ix=(d['prior']==0)&(d['safety']==1)
    # Rows are ordered by ending lane, smallest lane wins simultaneous writes.
    stamp=d['end'][ix]//width
    key=d['slot'][ix]*(ticks+2)+stamp
    u,first=np.unique(key,return_index=True)
    height=np.maximum(d['length'][ix][first]-8,0)
    code=stamp[first]*width+width-1-d['end'][ix][first]%width
    assert len(np.unique(code))==len(code)
    h=np.r_[height,0]
    c=np.r_[code,-1]
    # A short complete-start failure clears a slot. Include it in the search.
    j=np.searchsorted(u,slot*(ticks+2)+when-2,side='right')-1
    match=(j>=0)&(np.r_[u//(ticks+2),-1][j]==slot)&(h[j]>0)
    j[~match]=-1
    toss=np.random.Generator(np.random.PCG64(seed+907000)).integers(
        0,2**32,size=len(label),dtype=np.uint32)<2**31
    choose=np.r_[np.zeros(width,bool),toss]&match
    assert np.array_equal(offset,np.where(choose,h[j],0))
    assert np.array_equal(source,np.where(choose,c[j],-1))
    if timeline is not None:
        assert isinstance(timeline,dict) and not timeline
        def earliest(a):
            return int(np.min(a)) if len(a) else None
        first_after=earliest(stamp[first[height>0]]+2)
        begun=when<ticks
        timeline.update(first_permitted=first_after,first_offer=earliest(when[match&begun]),
                        first_play=earliest(when[choose&begun]),starts=int(begun.sum()),
                        eligible=int((match&begun).sum()),played=int((choose&begun).sum()))
        assert first_after is None or first_after>=10
        if timeline['first_play'] is not None:
            assert first_after<=timeline['first_offer']<=timeline['first_play']<ticks
    y=np.zeros(len(reset),dtype=np.int8)
    y[np.searchsorted(reset[:,0],row[:,1].astype(np.int64))]=2-d['safety']
    # Every lane must have a later reset for its start to be a completed episode.
    last=np.full(width,-1,dtype=np.int64)
    np.maximum.at(last,reset[:,0]%width,np.arange(len(reset)))
    assert (last>=0).all() and (when[last]>ticks-350).all() and not y[last].any()
    # Include unused snapshots when a later eligible draw was possible within the window.
    keep=(height>0)&(stamp[first]+2<=ticks-350)
    k=np.flatnonzero(keep)
    live=(when<=ticks-350)&match
    assert keep[j[live]].all()
    m=np.searchsorted(k,j[live])
    assert np.array_equal(k[m],j[live])
    ids=(u[k]//(ticks+2)).astype(np.int64)
    return dict(write=c[k],task=tasks[ids],slot=ids,prior=h[k],
                id=m,coins=choose[live],y=y[live],draw=when[live],
                writes=int((height>0).sum()),short=int((height==0).sum()),events=int(ix.sum()),
                offered_all=int((match&(when<ticks)).sum()),played=int((choose&(when<ticks)).sum()),
                unplayed=int(choose[when==ticks].sum()))


def tally(data,mask):
    # All pre-coin offers in the mature window, regardless of eventual reuse and outcomes.
    pick=mask[data['id']]
    m=data['id'][pick]
    y=data['y'][pick]
    c=data['coins'][pick]
    outcomes=np.bincount(3*c.astype(np.int64)+y,minlength=6).reshape(2,3)
    assert int(outcomes.sum())==len(m)
    offered=np.unique(m)
    use=m[c]
    z=y[c]
    key,first,count=np.unique(use,return_index=True,return_counts=True)
    n=int(mask.sum())
    assert np.all(count>0)
    many=count>=2
    first_out=z[first[many]]
    order=np.argsort(use,kind='stable')
    index=np.cumsum(count)-count
    assert np.array_equal(order[index],first)
    second=order[index[many]+1]
    assert np.array_equal(use[second],key[many])
    second_out=z[second]
    pairs=np.bincount(3*first_out+second_out,minlength=9).reshape(3,3)
    a=np.bincount(use[z==0],minlength=len(mask))[key]
    mix=int(((a>0)&(count>a)).sum())
    changes=int(((first_out==0)!=(second_out==0)).sum())
    same_tick=int(((data['draw'][pick][c][second])==
                   (data['draw'][pick][c][first[many]])).sum())
    assert 0<=changes<=mix<=pairs.sum()==many.sum()
    assert n>=len(offered)>=len(key)
    assert len(use)==outcomes[1].sum() and count.sum()==len(use)
    return dict(written=n,offered_states=len(offered),never_offered=n-len(offered),
                unused=n-len(key),once=int((count==1).sum()),repeated=int(many.sum()),
                mixed=mix,first_two_changed=changes,first_two_same_start_time=same_tick,
                first_two=pairs.tolist(),coin_outcomes=outcomes.tolist())


def stats(d):
    report={k:v for k,v in d.items() if isinstance(v,int)}
    allrows=tally(d,d['task']>=0)
    by_task=[tally(d,d['task']==i) for i in range(5)]
    age=np.searchsorted([8,24,120],d['prior'])
    by_prior=[tally(d,age==i) for i in range(4)]
    for field,value in allrows.items():
        for rows in (by_task,by_prior):
            assert np.array_equal(np.sum([x[field] for x in rows],axis=0),value)
    return dict(**report,all=allrows,by_task=by_task,by_prior=by_prior)


def read(root,arm,n,tasks):
    name=ARMS[arm]+'GrowplainS80U'+str(n)
    p=Path(name+'.json')
    audit=json.loads(p.read_bytes())
    assert audit['stem']==name and audit['age']==84000+n and audit['parent']==PARENT
    assert audit['entropy_on']==n and audit['solver_faults']==0 and audit['bank']==BANK
    result=[]
    for rank,seed in zip(audit['ranks'],(80,81),strict=True):
        place=root/name
        assert rank['seed']==seed
        control=checked(place/f'control-{seed}.pt',rank['record'])
        proof=checked(place/f'pool-{seed}.pt',rank['tape'])['recovery']
        failures=checked(place/f'coverage-control-{seed}.pt',rank['coverage'])['rows'].numpy()
        reset=control['draw_summary']['resets'].numpy()
        assert np.array_equal(control['slots']['cells'].numpy()%5,tasks)
        assert len(reset)==rank['completed']+WIDTH and len(failures)==rank['raw_failures']
        d=eligible(reset,failures,proof['rows'].numpy(),WIDTH,n*32,tasks,seed)
        x=stats(d)
        a=rank['recovery']
        assert x['events']==a['events'] and x['writes']+x['short']==a['slots_written']
        assert x['played']==a['played'] and x['unplayed']==a['last_unplayed']
        assert x['offered_all']==sum(sum(t) for t in a['starts'][2:])
        result.append(dict(seed=seed,**x))
    return dict(sha=digest(p),actor=audit['model']['sha'],ranks=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,n,out=sys.argv[1:]
    n=int(n)
    assert n in (36,4000)
    root=Path(folder)/'target20/search'
    cells,_=earlier(root)
    study=dict(steps=n*32,last_eligible=n*32-350,order=['success','unsafe','timeout'],
               arms={k:read(root,k,n,cells%5) for k in ARMS if k.startswith('back')})
    with open(out,'x') as f:
        json.dump(study,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    for arm,r in study['arms'].items():
        print(arm,[(s['all']['offered_states'],s['all']['repeated'],s['all']['first_two_changed'])
                   for s in r['ranks']])
