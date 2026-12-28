"""Can two earlier natural retries find states whose next two retries disagree?
All identities include the attempt, seed and write, not merely the training slot.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from return_reuse import eligible,stats
from dense_exposure import ARMS,PARENT,BANK,WIDTH,checked,earlier,digest

ORDER=['SS','SF','FF']
AGE=[8,24,120]


def ends(at,width):
    """The next reset in this lane gives the clock at which its current result became known."""
    assert at.dtype==np.int64 and np.all(np.diff(at)>0)
    lane=at%width
    i=np.argsort(lane,kind='stable')
    orig,nxt=i[:-1],i[1:]
    ok=lane[nxt]==lane[orig]
    done=np.full(len(at),-1,np.int64)
    done[orig[ok]]=at[nxt[ok]]//width
    assert (done<0).sum()==width and (done[orig[ok]]>at[orig[ok]]//width).all()
    return done


def events(d,reset,rows,lab,width,ticks):
    at=reset[:,0].astype(np.int64)
    done=ends(at,width)
    hit=(np.r_[np.zeros(width,int),lab[:,1]]>0)&(at//width<=ticks-350)
    starts=at[hit]
    finish=done[hit]
    chosen=d['coins']
    assert np.array_equal(starts//width,d['draw'][chosen])
    assert np.array_equal(reset[hit,1],d['slot'][d['id'][chosen]])
    assert np.array_equal(np.r_[np.full(width,-1,int),lab[:,0]][hit],d['write'][d['id'][chosen]])
    f=np.searchsorted(at,rows[:,1].astype(np.int64))
    assert np.array_equal(at[f],rows[:,1]) and np.array_equal(done[f],rows[:,0].astype(np.int64)//width+1)
    assert (finish>=1).all() and (finish+d['prior'][d['id'][chosen]]-starts//width<=350).all()
    return finish


def classify(d,finish):
    """First two in launch order. A new launch on the later closing clock is too early."""
    coin=d['coins']
    assert len(finish)==coin.sum() and np.all(np.diff(d['draw'])>=0)
    hit=d['id'][coin]
    draw=d['draw'][coin]
    y=d['y'][coin]
    assert (finish>draw).all()
    order=np.argsort(hit,kind='stable')
    key,ix,n=np.unique(hit[order],return_index=True,return_counts=True)
    j=n>=2
    ids=key[j]
    a,b=order[ix[j]],order[ix[j]+1]
    cls=(y[a]>0).astype(int)+(y[b]>0)
    ready=np.maximum(finish[a],finish[b])
    due=np.full(len(d['write']),np.iinfo(np.int64).max)
    due[ids]=ready
    assert np.all(draw[b]<=ready)
    after=np.flatnonzero(draw>due[hit])
    late=after[np.argsort(hit[after],kind='stable')]
    state,start,total=np.unique(hit[late],return_index=True,return_counts=True)
    size=len(ids)
    i=np.searchsorted(ids,state)
    assert np.array_equal(ids[i],state)
    following=np.zeros(size,int)
    following[i]=total
    walk=np.full((size,2),-1,int)
    walk[i,0]=y[late[start]]
    z=total>=2
    walk[i[z],1]=y[late[start[z]+1]]
    # First opportunity after readiness, before looking at the fresh independent coin.
    offer=np.flatnonzero(d['draw']>due[d['id']])
    first,pos=np.unique(d['id'][offer],return_index=True)
    dest=np.searchsorted(ids,first)
    which=offer[pos]
    fold=np.full(size,-1,int)
    fold[dest]=3*coin[which].astype(int)+d['y'][which]
    assert (fold[following>0]>=0).all()
    assert (following<=n[j]-2).all()
    return dict(ids=ids,cls=cls,task=d['task'][ids],age=np.searchsorted(AGE,d['prior'][ids]),
                walk=walk,offer=fold,extra=n[j]-2-following,more=following,
                same=draw[a]==draw[b],initial=ready,eligible=len(key),one=int((~j).sum()))


def split(r,mask):
    idx=mask
    w=r['walk'][idx]
    m=r['more'][idx]
    nxt=m>=1
    both=m>=2
    assert np.array_equal(nxt,w[:,0]>=0) and np.array_equal(both,w[:,1]>=0)
    x=w[both]
    pair=np.bincount(x[:,0]*3+x[:,1],minlength=9).reshape(3,3)
    later=np.bincount(w[nxt,0],minlength=3)
    offer=r['offer'][idx]
    table=np.bincount(offer[offer>=0],minlength=6).reshape(2,3)
    assert table[1].sum()<=nxt.sum()<=table.sum()<=len(m)
    return dict(states=len(m),skipped=int(r['extra'][idx].sum()),tie=int(r['same'][idx].sum()),
                offered=table.tolist(),next=later.tolist(),pairs=pair.tolist(),
                eligible=int(both.sum()),changed=int(pair[0,1:].sum()+pair[1:,0].sum()))


def panel(r):
    out=[]
    for c in range(3):
        group=r['cls']==c
        a=split(r,group)
        cells=[[split(r,group&(r['age']==j)&(r['task']==t)) for j in range(4)] for t in range(5)]
        for k,v in a.items():
            assert np.array_equal(np.sum([one[k] for row in cells for one in row],axis=0),v)
        out.append(dict(summary=a,cells=cells))
    return out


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
        ready=events(d,reset,failures,proof['rows'].numpy(),WIDTH,n*32)
        r=classify(d,ready)
        groups=panel(r)
        assert len(r['ids'])==x['all']['repeated'] and r['one']==x['all']['once']
        assert groups[1]['summary']['states']==x['all']['first_two_changed']
        assert sum(t['summary']['tie'] for t in groups)==x['all']['first_two_same_start_time']
        result.append(dict(seed=seed,reset=rank['record'],recovery=rank['tape'],coverage=rank['coverage'],
                           written=x['all']['written'],once=r['one'],unused=x['all']['unused'],groups=groups))
    return dict(sha=digest(p),actor=audit['model']['sha'],ranks=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,n,out=sys.argv[1:]
    n=int(n)
    assert n in (36,4000)
    root=Path(folder)/'target20/search'
    cells,_=earlier(root)
    study=dict(steps=n*32,last_eligible=n*32-350,order=['success','unsafe','timeout'],ages=AGE,classes=ORDER,
               arms={k:read(root,k,n,cells%5) for k in ARMS if k.startswith('back')})
    with open(out,'x') as f:
        json.dump(study,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    for arm,x in study['arms'].items():
        print(arm,[[sum(s['groups'][i]['summary'][k] for s in x['ranks']) for k in ('states','eligible','changed')] for i in range(3)])
