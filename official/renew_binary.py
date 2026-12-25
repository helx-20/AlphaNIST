"""Failure-label variance on observed complete starts, conditional on the paired endpoints."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from renew_traffic import digest,load,METHODS,TASKS,W,check_origins


def lookup(times,ids):
    j=np.searchsorted(times,ids)
    assert (j<len(times)).all() and np.array_equal(times[j],ids)
    return j


def ledger(at,slot,w,task,moves,failed,steps,*,minimum=32,save_age=False):
    """w is the actual, float32-rounded birth weight for each draw, including unused draws."""
    assert len(at)==len(slot)==len(w) and np.all(np.diff(at)>0)
    assert np.array_equal(at[:W],np.arange(W)) and at[-1]<(steps+1)*W
    assert np.all(np.isfinite(w)&(w>0)&(w<2.0971))
    assert len(moves.shape)==2 and moves.shape[1]==11 and failed.shape[1]==7
    tick,src,dst,_,root,chosen,drop,age=moves[:,:8].astype(np.int64).T
    assert minimum in (8,32)
    assert np.array_equal(root,(tick-age)*W+src) and np.all((age>=minimum)&(age<=128))
    assert (tick<steps).all() and len(set(root))==len(root)
    s=lookup(at,root)
    y=lookup(at,tick*W+dst)
    assert len(np.unique(y))==len(y) and not np.intersect1d(s,y).size
    assert np.array_equal(slot[s],chosen) and np.array_equal(slot[y],drop)
    assert np.array_equal(w[s],moves[:,8].astype(np.int32).view(np.float32))
    # First later reset, including a reset exactly at the final boundary.
    birth=at//W
    order=np.argsort(at%W,kind='stable')
    a=at[order]
    assert np.array_equal(np.unique(a%W),np.arange(W))
    nxt=np.r_[a[1:],(steps+2)*W]
    end=np.full(len(at),-1,np.int64)
    known=(a%W)==(nxt%W)
    end[order[known]]=nxt[known]//W
    assert np.all((end<0)|((end>birth)&(end<=steps)&(end-birth<=350)))
    assert np.all((end[s]<0)|(end[s]>tick))
    # Tick zero of a borrowed lane is never an additional root.
    keep=birth<=steps-350
    keep[y]=False
    assert np.all(end[keep]>=0)
    both=keep[s]
    assert np.all(end[y[both]]>=0)
    split=np.zeros(len(at),bool)
    split[s]=True
    ids,roots,index=failed[:,:3].astype(np.int64).T
    assert np.array_equal(failed[:,:3],np.c_[ids,roots,index])
    assert len(np.unique(ids))==len(ids)
    rows=lookup(at,roots)
    assert not np.isin(rows,y).any() and np.array_equal(slot[rows],index)
    np.testing.assert_array_equal(failed[:,4],w[rows]*np.where(split[rows],.5,1.))
    # Independent bit for each side. Check termination tick, lane and parent.
    first=ids%W==roots%W
    assert split[rows[~first]].all()
    yes=rows[first]
    assert len(np.unique(yes))==len(yes)
    assert np.array_equal(ids[first],(end[yes]-1)*W+at[yes]%W)
    copy=np.full(len(at),-1,np.int64)
    copy[s]=y
    other=rows[~first]
    j=copy[other]
    assert len(np.unique(other))==len(other) and (j>=0).all()
    assert np.array_equal(ids[~first],(end[j]-1)*W+at[j]%W)
    flags=np.zeros(len(at),np.int8)
    flags[yes]=1
    flags[other]+=1
    assert (flags[~split]<=1).all()
    tail=end-birth
    extra=np.zeros(len(at),np.int32)
    extra[s[both]]=tail[y[both]]
    avg=np.zeros(len(at))
    avg[s[both]]=(end[s[both]]-tick[both]+extra[s[both]])*.5
    assert np.all((extra[keep]>0)==split[keep])
    steps0=tail+extra-avg
    assert ((steps0[keep]>=1)&(steps0[keep]<=350)).all()
    target=flags/np.where(split,2.,1.)
    assert np.all(np.isin(target,[0.,.5,1.]))
    assert np.isclose(np.sum(w[keep]*target[keep]),failed[keep[rows],4].sum(),atol=1.e-6,rtol=1.e-12)
    output={}
    if save_age:
        ages=np.zeros(len(at),np.uint8)
        ages[s]=age
        output['age']=ages[keep]
    return dict(**output,at=birth[keep],task=task[slot[keep]],w=w[keep].astype(np.float64),
                split=split[keep],label=target[keep],single=steps0[keep],
                extra=avg[keep],actual=extra[keep])


def moments(w,split,label,single,extra,actual):
    """Store additive terms only. Split Y=(A+B)/2 and E_coin Y^2=(A+B)/2 for binary labels."""
    w2=w*w
    differ=label==.5
    u=w*label
    assert not (differ&~split).any()
    return dict(roots=len(w),weight=float(w.sum()),square=float(w2.sum()),
                actual_copy=int(actual.sum()),extra=float(extra.sum()),base=float(single.sum()),
                split=int(split.sum()),opposite=int(differ.sum()),both=int(((label==1)&split).sum()),
                raw=int(label.sum()+label[split].sum()),mass=float(u.sum()),
                once=float(w2@label),twice=float(u@u),opposite_w2=float(w2[differ].sum()))


def total(rows):
    assert rows
    return {k:sum(row[k] for row in rows) for k in rows[0]}


def finish(d):
    n=d['roots']
    z=d['weight']
    assert n>0 and z>0
    change=d['opposite_w2']*.25
    assert np.isclose(change,d['once']-d['twice'],atol=1.e-8,rtol=1.e-10)
    ht=d['mass']/n
    sn=d['mass']/z
    overhead=d['extra']/d['base']
    assert np.isclose(d['base']+d['extra'],round(d['base']+d['extra']))
    def calc(den,score,center):
        before=d['once']-center
        after=d['twice']-center
        assert before>=after-1.e-8 and after>=-1.e-8
        out=dict(mean=score,denominator=den,coin=change/den**2,
                 single=before/den**2,paired=after/den**2)
        if before>1.e-12:
            out.update(saved=change/before,cost_adjusted=(1+overhead)*after/before-1)
        return out
    return dict(**d,overhead=overhead,min_saved=overhead/(1+overhead),
                plain=calc(n,ht,n*ht**2),
                normalized=calc(z,sn,2*sn*d['once']-sn**2*d['square']))

def worker(folder,r,arm,n,*,minimum=32,save_age=False):
    u=r['seed']
    def take(f,k):
        p=folder/(f+'-'+str(u)+'.pt')
        assert digest(p)==r[k]
        return load(p)
    b=take(arm,'record')
    moves=take('pool','tape')['moves'].numpy() if arm=='tree' else np.empty((0,11),np.int32)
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
    table=ledger(at,slot,weight,b['slots']['cells'].numpy()%5,moves,failures,n*32,minimum=minimum,save_age=save_age)
    del b,moves,failures
    v=table.pop('task')
    born=table.pop('at')
    ages=table.pop('age',None)
    def part(mask):
        return moments(**{k:x[mask] for k,x in table.items()})
    by_task=[part(v==i) for i in range(5)]
    by_window=[part(born//32000==i) for i in range((n+999)//1000)]
    a,c=map(total,[by_task,by_window])
    for k in a:
        assert np.isclose(a[k],c[k],rtol=1.e-11,atol=1.e-8)
    out=dict(seed=u,n=len(at),used=len(v),tasks=by_task,periods=by_window)
    if save_age:
        assert np.array_equal(ages>0,table['split'])
        out['age_parts']=[part((ages>=lo)&(ages<hi)) for lo,hi in ((0,1),(8,32),(32,64),(64,96),(96,129))]
        rebuilt=total(out['age_parts'])
        for k in a:
            assert np.isclose(a[k],rebuilt[k],rtol=1.e-11,atol=1.e-8)
    return out


def run(root,n,*,methods=METHODS,first=74,sprint_age=32,save_age=False):
    assert sprint_age in (8,32) and (sprint_age==32 or methods.get("sprint")=="RenewSprint")
    assert first in (74,76)
    begin=72000 if first==74 else 76000
    assert n in (36,4000)
    out={}
    anchors={}
    for method,stem in methods.items():
        name=stem+f'S{first}U'+str(n)
        path=Path(name+'.json')
        d=json.loads(path.read_bytes())
        assert d['stem']==name and d['solver_faults']==0 and d['entropy_on']==n==d['updates']
        assert d['age']==begin+n and d['entropy_off']==0
        assert (d['arm']=='control')==(method=='plain')
        anchors[method]=(d['initial'],d['start'],d['first'])
        folder=root/'target20'/'search'/name
        rows=[worker(folder,r,d['arm'],n,minimum=sprint_age if method=='sprint' else 32,save_age=save_age)
              for r in d['ranks']]
        assert [r['seed'] for r in rows]==[first,first+1]
        tasks=[total(pair) for pair in zip(*(r['tasks'] for r in rows),strict=True)]
        periods=[finish(total(pair)) for pair in zip(*(r['periods'] for r in rows),strict=True)]
        combined=finish(total(tasks))
        assert combined['roots']==sum(r['used'] for r in rows)
        assert combined['raw']<=d['total']['failed']
        assert (combined['split']==0)==(method=='plain')
        out[method]=dict(proof=digest(path),ranks=rows,tasks=tasks,periods=periods,all=combined)
    check_origins(anchors,first)
    return dict(updates=n,margin=350,tasks=TASKS,groups=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
