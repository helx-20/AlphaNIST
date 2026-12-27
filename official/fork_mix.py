"""Decompose training-window success into task mix and within-task changes, using actual reset times."""
import ast,sys,json
from pathlib import Path
import numpy as np
from action_train_end import W,MARGIN,TASKS,find,digest

ARMS={89:('baseredo','focuspair','meanredo','riskmean'),
      93:('aimzero','aimstep','rayzero','raystep')}
COUNT=('offers','dropped','opened','opened_prior','copies','carry_in','carry_out',
       'completed','copy_completed','clean','safety','timeout','steps')


def windows(at,slot,tasks,moves,failed,cut,span,w=W):
    """A start at tick a acts in [a,b). A path ending at b gets its final action at b-1."""
    assert 0<span<=cut and at.shape==slot.shape and (np.diff(at)>0).all()
    assert np.array_equal(at[:w],np.arange(w))
    assert (slot>=0).all() and (slot<len(tasks)).all() and np.isin(tasks,np.arange(5)).all()
    assert moves.shape[1]==11 and failed.shape[1]==7
    t,src,dst,_,root,chosen,drop,age=moves[:,:8].astype(np.int64).T
    assert np.array_equal(root,(t-age)*w+src)
    assert np.all((src!=dst)&(dst>=0)&(dst<w)&(src>=0)&(src<w)&(age>0))
    parent=find(at,root)
    child=find(at,t*w+dst)
    assert len(np.unique(np.r_[parent,child]))==2*len(t)
    assert np.array_equal(slot[parent],chosen) and np.array_equal(slot[child],drop)
    actual=slot.copy()
    actual[child]=chosen
    lo,hi=cut-span,cut+span
    # At most 350 actions from reset to the natural terminal. Keep the full left margin.
    q,z=np.searchsorted(at,[max(0,lo-MARGIN)*w,(hi+1)*w])
    ids=at[q:z]
    starts=ids//w
    order=np.argsort(ids%w,kind='stable')
    path=ids[order]
    nxt=np.r_[path[1:],(hi+2)*w]
    end=np.full(len(path),hi+1,dtype=np.int64)
    valid=(path%w)==(nxt%w)
    end[order[valid]]=nxt[valid]//w
    assert (end>starts).all() and (end-starts<=MARGIN).all()
    assert np.all(starts[order[np.r_[True,np.diff(path%w)>0]]]<=lo)
    assert len(np.unique(path%w))==w
    iscopy=actual[q:z]!=slot[q:z]
    activechild=child[(child>=q)&(child<z)]-q
    iscopy[activechild]=True
    assert iscopy.sum()==len(activechild)
    # A copy can have the same slot as the draw it replaces.
    task=tasks[actual[q:z]]
    offered=tasks[slot[q:z]]
    k,u,h,unsafe=failed[:,:4].astype(np.int64).T
    sel=(k>=lo*w)&(k<hi*w)
    k,u,h,unsafe=(a[sel] for a in (k,u,h,unsafe))
    assert len(k)==len(np.unique(k)) and np.isin(unsafe,[0,1]).all()
    p=find(at,u)
    assert np.array_equal(slot[p],h)
    find(ids,k+w)
    te=(end-1)*w+ids%w
    j=np.argsort(te)
    where=j[find(te[j],k)]
    assert np.array_equal(actual[q:z][where],h)
    assert np.array_equal(iscopy[where],k%w!=u%w)
    assert np.array_equal(ids[where[~iscopy[where]]],u[~iscopy[where]])
    cp=np.argsort(child)
    borrowed=iscopy[where]
    assert np.array_equal(root[cp[find(child[cp],where[borrowed]+q)]],u[borrowed])
    result=np.zeros(len(task),np.uint8)
    result[where]=2-unsafe
    counts=[]
    for left,right in ((lo,cut),(cut,hi)):
        begin=(starts>=left)&(starts<right)
        over=(end>left)&(end<=right)
        carry=lambda x:(starts<x)&(end>x)
        assert int((begin|carry(left)).sum())==int((over|carry(right)).sum())
        def num(m,c=task):
            return np.bincount(c[m],minlength=5)
        ticks=np.maximum(0,np.minimum(right,end)-np.maximum(left,starts))
        used=begin&~iscopy
        row=np.array([num(begin,offered),num(begin&iscopy,offered),num(used),num(used&(starts<=cut)) if left==cut else np.zeros(5,int),
                      num(begin&iscopy),num(carry(left)),num(carry(right)),num(over),num(iscopy&over),
                      *[num(over&(result==i)) for i in (0,1,2)],np.bincount(task,weights=ticks,minlength=5).astype(int)])
        validate(row,w*span)
        counts.append(row)
    np.testing.assert_array_equal(counts[0][6],counts[1][5])
    return np.array(counts)


def validate(x,budget):
    assert x.shape==(len(COUNT),5) and x.dtype.kind in 'iu' and (x>=0).all()
    offer,drop,opened,early,copies,carry,late,done,dup,success,bad,timeout,steps=x
    assert (offer==opened+drop).all() and (early<=opened).all()
    assert drop.sum()==copies.sum() and (done>=dup).all()
    assert (opened+copies+carry==late+done).all()
    assert (success+bad+timeout==done).all() and steps.sum()==budget


def decompose(x):
    n=x[:,7]
    result=x[:,9:12]
    assert n.shape==(2,5) and (n>0).all() and np.array_equal(result.sum(1),n)
    q=n/n.sum(1,keepdims=True)
    r=result/n[:,None,:]
    raw=(q[:,None,:]*r).sum(2)
    mix=(q[1]-q[0])*r.mean(0)
    within=(r[1]-r[0])*q.mean(0)
    np.testing.assert_allclose(mix+within,q[1]*r[1]-q[0]*r[0],rtol=0,atol=2e-15)
    np.testing.assert_allclose((mix+within).sum(1),raw[1]-raw[0],rtol=0,atol=2e-15)
    return {k:(100*v).tolist() for k,v in dict(raw=raw,mix=mix,within=within,fixed=r.mean(2)).items()}


def rank(folder,r,cut,span):
    import torch
    def read(file,key):
        f=folder/f"{file}-{r['seed']}.pt"
        assert digest(f)==r[key]
        return torch.load(f,weights_only=True,map_location='cpu')
    tree=read('tree','record')
    s=tree['draw_summary']
    tasks=tree['slots']['cells'].numpy().astype(int)%5
    at,slot=s['resets'].numpy().astype(np.int64).T
    assert at.size==r['total_draws']
    assert s['after']==[cut,r['steps']//W] and at[-1]<(s['after'][-1]+1)*W
    assert np.searchsorted(at,(cut+1)*W)==s['reset_offset'][0]
    q=s['versions'].numpy()
    assert q.shape==(3,262144) and np.all(q>0.)
    mass=np.array([np.bincount(tasks,weights=p,minlength=5) for p in q[:2]])
    np.testing.assert_allclose(mass.sum(1),1.,atol=1.e-10,rtol=0.)
    del tree,s
    moves=read('pool','tape')['moves'].numpy()
    failed=read('coverage-tree','coverage')['rows'].numpy()
    assert len(moves)==r['branches']['copies'] and len(failed)==r['raw_failures']
    return mass,windows(at,slot,tasks,moves,failed,cut,span)


def job_stem(group,tag,seed,n):
    assert tag in ARMS[group] and seed in (74,76) and n in (36,4000)
    disk='riskretry' if (group,tag,seed)==(89,'riskmean',76) else tag
    return f'Renew{disk.capitalize()}S{seed}U{n}'


def collect(root,group,seed=74,n=4000):
    import torch
    torch.set_num_threads(2)
    assert group in ARMS and seed in (74,76) and n in (36,4000)
    cut,span=(64000,3200) if n==4000 else (512,512)
    results={}
    for tag in ARMS[group]:
        stem=job_stem(group,tag,seed,n)
        file=Path(stem+'.json')
        r=json.loads(file.read_bytes())
        assert r['stem']==stem and r['solver_faults']==0 and r['entropy_on']==n and r['ticks']==32*n
        assert [a['seed'] for a in r['ranks']]==[seed,seed+1]
        src=file.with_suffix('.log')
        assert digest(src)==r['log']
        a,b=[rank(root/'target20'/'search'/stem,t,cut,span) for t in r['ranks']]
        assert np.array_equal(a[0],b[0]) and r['refresh'][0]['fit']['at']==cut
        np.testing.assert_allclose(a[0][1],r['refresh'][0]['q'],atol=1e-10,rtol=0.)
        x=a[1]+b[1]
        if n==4000:
            lines=src.read_text().splitlines()
            for k,tick in enumerate((cut,cut+span)):
                rows=[ast.literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith(f'FIVE_WINDOW {tick} ')]
                assert len(rows)==1
                np.testing.assert_array_equal(np.asarray(rows[0])[:,:4].T,x[k,[12,7,9,10]])
                risk=[ast.literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith(f'RISK_WINDOW {tick} ')]
                assert len(risk)==1
                for j,item in enumerate(risk[0]):
                    assert item['done']==x[k,7,j] and item['failed']==x[k,10:,j][:2].sum()
        results[tag]=dict(file=file.name,source=digest(file),mass=a[0].tolist(),
                          ranks=[a[1].tolist(),b[1].tolist()],effects=decompose(x))
    return dict(code=digest(Path(__file__)),tasks=TASKS,fields=COUNT,cut=cut,span=span,group=group,
                seed=seed,updates=n,runs=results)


if __name__=='__main__':
    assert len(sys.argv)==5
    print(json.dumps(collect(Path(sys.argv[1]),*map(int,sys.argv[2:])),indent=1,allow_nan=False))
