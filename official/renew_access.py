"""Replay all active lanes at actual fork instants. Reranks never alter the live risk set."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from renew_traffic import digest,load,METHODS,TASKS,W
from renew_binary import lookup

LABELS=['success','safety','timeout']
BINS=['split','end_by_32','gap','no_space','rank_21_40','rank_41_80','rank_above_80']
SWAP=['neither','lost','gained','both']


def choices(ids,score,w,n):
    assert (np.diff(ids)>0).all()
    # ids in original lane order. Stable ranking even on the counterfactual tie boundary.
    ix=np.argsort(-score,kind='stable')
    plain=score/(w.astype(np.float64)**2)
    jx=np.argsort(-plain,kind='stable')
    border=int(n>0 and len(ids)>n and plain[jx[n-1]]==plain[jx[n]])
    return ix,jx[:n],border


def classify(split,best,dur):
    assert np.all((best[split]>=1)&(best[split]<=20))
    assert np.all((best==0)|(dur>=33))
    return np.select([split,dur<=32,best==0,best<=20,best<=40,best<=80],np.arange(6),6)


def check(at,slot,w,task,tape,failed,steps,observer=None):
    # Reject destination roots, including completed first cycles of copied lanes.
    moves=tape['moves'].numpy().astype(np.int64)
    tick,src,dst,_,root,chosen,drop,age=moves.T[:8]
    s=lookup(at,root)
    y=lookup(at,tick*W+dst)
    assert np.all(np.diff(at)>0) and np.array_equal(at[:W],np.arange(W))
    assert np.array_equal(root,(tick-age)*W+src)
    assert np.array_equal(slot[s],chosen) and np.array_equal(slot[y],drop)
    assert np.array_equal(w[s],moves[:,8].astype(np.int32).view(np.float32))
    assert len(np.unique(s))==len(s) and len(np.unique(y))==len(y) and not np.intersect1d(s,y).size
    birth=(at//W).astype(np.int32)
    lane=(at%W).astype(np.int32)
    keep=birth<=steps-350
    keep[y]=False
    order=np.argsort(lane,kind='stable')
    end=np.full(len(at),steps+1,np.int32)
    end[order[:-1]]=np.where(np.diff(lane[order])==0,birth[order[1:]],steps+1)
    del order
    dur=end-birth
    assert (dur>=1).all() and (dur[keep]<=350).all() and (end[s]>tick).all()
    split=np.zeros(len(at),bool)
    split[s]=True
    ids,roots,slots,safe=failed[:,:4].astype(np.int64).T
    assert np.isin(safe,[0,1]).all() and np.all(np.diff(ids)>0)
    a=lookup(at,roots)
    assert np.array_equal(slot[a],slots)
    np.testing.assert_array_equal(failed[:,4],w[a]*np.where(split[a],.5,1.))
    first=ids%W==roots%W
    ii=a[first]
    assert np.array_equal(ids[first],(end[ii].astype(np.int64)-1)*W+lane[ii])
    assert len(np.unique(ii))==len(ii) and not np.intersect1d(ii,y).size
    label=np.zeros(len(at),np.int8)
    label[ii]=2-safe[first]
    assert (dur[label==2]==350).all()
    # Latest reset per lane at each tick multiple of 8, before that tick's transfer.
    positions=np.full((steps//8+1,W),-1,np.int32)
    np.maximum.at(positions,((birth+7)//8,lane),np.arange(len(at),dtype=np.int32))
    np.maximum.accumulate(positions,axis=0,out=positions)
    stop=np.full(len(at),steps+1,np.int32)
    stop[s]=tick
    stop[y]=0
    scores=tape['scores'].numpy()
    budgets=tape['budget'].numpy()
    assert scores.shape==(steps//8-1,W) and np.isfinite(scores).all() and scores.min()>=0
    assert budgets.shape==(len(scores),4)
    best=np.zeros(len(at),np.int16)
    alt=np.zeros(len(at),np.int16)
    if observer is not None:
        observer.start(keep,birth,label,task,slot,dur,w,tape,steps)
    j=ties=0
    records=np.zeros((3,4),np.int64)
    for i,(z,(active,fresh,wish,k)) in enumerate(zip(scores,budgets,strict=True)):
        t=(i+1)*8
        q=positions[i+1]
        b=t-birth[q]
        ids=np.flatnonzero((b>=32)&(b<=128)&(stop[q]>=t))
        assert len(ids)==active and (b==0).sum()==fresh and min(20,active)==wish
        assert k==min(wish,fresh//2)
        r=q[ids]
        ix,jx,tie=choices(ids,z[ids],w[r],k)
        ties+=tie
        rr=r[ix]
        assert np.array_equal(rr[:k],s[j:j+k]) and (tick[j:j+k]==t).all()
        if observer is not None:
            observer.add(t,q,b,stop,ids,z,k,rr[:k],int(fresh))
        j+=k
        pos=np.arange(1,len(r)+1,dtype=np.int16)
        best[rr]=np.where(best[rr]>0,np.minimum(best[rr],pos),pos)
        alt[r[jx]]+=1
        # Same check, same eligible set, slot-by-slot counts with duplicate roots allowed.
        for c,pool in enumerate((rr[:k],r[jx])):
            valid=pool[keep[pool]]
            records[:,c]+=np.bincount(label[pool],minlength=3)
            records[:,c+2]+=np.bincount(label[valid],minlength=3)
    assert j==len(s)==int(tape['skipped'])
    # Verify that every unselected original either had no check or has a real rank.
    firstcheck=((birth+39)//8)*8
    assert np.array_equal((best>0)[keep],(firstcheck<end)[keep])
    bins=classify(split[keep],best[keep],dur[keep])
    swap=split[keep].astype(np.int8)+2*(alt[keep]>0)
    assert (bins==0).sum()==int(keep[s].sum())
    assert (bins==3).sum()==0 or np.any(budgets[:,3]<budgets[:,2])
    f=label[keep]
    weight=w[keep].astype(np.float64)
    kind=task[slot[keep]]
    def tab(ix,n):
        key=(kind*3+f)*n+ix
        def counts(v=None):
            return np.bincount(key,weights=v,minlength=5*3*n).reshape(5,3,n)
        return dict(n=counts().tolist(),w=counts(weight).tolist())
    stats=tab(swap,len(SWAP))
    assert np.array_equal(records[:,2],np.array(stats['n']).sum(0)[:,[1,3]].sum(1))
    assert int(alt.sum())==j and int(alt[keep].sum())==records[:,3].sum()
    if observer is not None:
        observer.finish(split)
    return dict(used=int(keep.sum()),selected=int(j),ties=int(ties),slots=records.tolist(),
                best=tab(bins,len(BINS)),swap=stats,restricted=int((budgets[:,3]<budgets[:,2]).sum()))


def worker(folder,r,arm,n,observer=None):
    u=r['seed']
    def take(f,k):
        p=folder/(f+'-'+str(u)+'.pt')
        assert digest(p)==r[k]
        return load(p)
    b=take(arm,'record')
    tape=take('pool','tape')
    failures=take('coverage-'+arm,'coverage')['rows'].numpy()
    assert len(failures)==r['raw_failures']
    d=b['draw_summary']
    at,slot=d['resets'].numpy().astype(np.int64).T
    assert len(at)==r['total_draws']==d['total']
    p=b['p'].numpy()
    q=d['versions'].numpy()
    assert q.shape==(3,len(p)) and len(p)==262144
    np.testing.assert_allclose(q.sum(1),np.ones(3),atol=1.e-10,rtol=0)
    offsets=d['reset_offset']
    assert d['after']==[512 if n==36 else 64000,n*32]
    assert offsets==np.searchsorted(at//W,d['after'],side='right').tolist()
    weight=np.empty(len(at),dtype=np.float32)
    for j,(l,h) in enumerate(zip([0,*offsets],[*offsets,len(at)],strict=True)):
        ratio=p/q[j]
        weight[l:h]=ratio[slot[l:h]]
    if observer is not None:
        observer.law(q[0])
    report=check(at,slot,weight,b['slots']['cells'].numpy()%5,tape,failures,n*32,observer)
    return dict(seed=u,**report)


def run(root,n):
    assert n in (36,4000)
    out={}
    for method in ('head','duration'):
        name=METHODS[method]+'S74U'+str(n)
        path=Path(name+'.json')
        d=json.loads(path.read_bytes())
        assert d['stem']==name and d['solver_faults']==0 and d['entropy_on']==n==d['updates']
        assert d['rule']==method and d['limit']==20 and d['arm']=='tree'
        rows=[worker(root/'target20'/'search'/name,r,d['arm'],n) for r in d['ranks']]
        assert [r['seed'] for r in rows]==[74,75]
        def sums(k,col):
            return np.array([r[k][col] for r in rows]).sum((0,1))
        groups={k:{v:sums(k,v).tolist() for v in ('n','w')} for k in ('best','swap')}
        for v in ('n','w'):
            np.testing.assert_allclose(sums('best',v).sum(1),sums('swap',v).sum(1),rtol=1.e-12)
        out[method]=dict(proof=digest(path),ranks=rows,**groups)
    return dict(updates=n,margin=350,tasks=TASKS,labels=LABELS,bins=BINS,swap=SWAP,groups=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
