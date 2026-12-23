"""Count first recorded failures by global initial state, carrying the actual 54k–64k history."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from finish_lock import expand,ORIGINS,TRIALS,spec,source
from flat_source import SOURCE
from global_cohorts import inspect,period,complete
from grow_future import audit
from grow_source import PARENTS
from pool_catalog import SIZE,WIDTH
from pool_evidence import inputs
from pool_publish import BANK,REFERENCE,OFFICIAL
from state_risk import load,digest
from target_training import fingerprint

EPOCH=32000
BASE='flatplain'
LABELS=('not_drawn','displaced_only','unfinished','terminated')
ABC='ABC'


def mask_info(mask,tasks):
    assert mask.dtype==np.bool_ and mask.shape==tasks.shape
    return dict(total=int(mask.sum()),by_task=np.bincount(tasks[mask],minlength=5).tolist(),
                sha=sha256(np.packbits(mask,bitorder='little').tobytes()).hexdigest())


def mark(index,size=SIZE):
    assert index.dtype.kind in 'iu' and (index>=0).all() and (index<size).all()
    mask=np.zeros(size,dtype=bool)
    mask[index]=True
    return mask


def failures(rows,start,stop,size=SIZE):
    # Use observed termination time, including paths born in an earlier interval.
    assert start<stop
    return mark(np.concatenate([r['slot'][(r['terminal']>=start)&(r['terminal']<stop)] for r in rows]),size)


def bill(root,d,cut):
    assert cut<=d['updates']*32
    rows=[]
    for r in d['ranks']:
        s=r['seed']
        path=root/'target20'/'search'/d['stem']/f"coverage-{d['arm']}-{s}.pt"
        assert digest(path)==r['coverage']
        pack=load(path)
        assert pack['ticks']==d['updates']*32 and pack['n']==WIDTH and pack['loss']
        assert pack['fields'][:4]==['index','root','slot','safety']
        a=pack['rows'].numpy()
        assert a.shape==(r['raw_failures'],7) and (np.diff(a[:,0])>0).all()
        end,origin,slot=a[:,:3].astype(np.int64).T
        assert np.array_equal(a[:,:3],np.stack([end,origin,slot],1))
        assert end.min()>=0 and end.max()<WIDTH*pack['ticks']
        assert np.all((end//WIDTH>=origin//WIDTH)&(end//WIDTH-origin//WIDTH<=349))
        rows.append(dict(terminal=end//WIDTH,slot=slot))
    return failures(rows,0,cut)


def history(root,name,tasks):
    # Never include the original 59k cooldown when tracing the 58k restart.
    assert name in (*ORIGINS,BASE)
    tag=SOURCE if name==BASE else PARENTS[name]['job']
    path=Path(tag+'.json')
    d=json.loads(path.read_bytes())
    assert d['stem']==tag and d['updates']==5000 and d['start']==OFFICIAL and not d['solver_faults']
    assert d['log']==digest(path.with_suffix('.log')) and d['reference']['sha']==REFERENCE
    assert [r['seed'] for r in d['ranks']]==[66,67]
    assert d['arm']==('tree' if name=='growtree' else 'control')
    if name!=BASE:
        assert PARENTS[name]['records']==[r['record'] for r in d['ranks']]
    mask=bill(root,d,4*EPOCH)
    return mask,dict(stem=tag,audit=digest(path),prior=mask_info(mask,tasks))


def rows_for(root,d,p,seeds):
    tag=d['stem']
    mode=d['arm']
    assert d['reference']['sha']==REFERENCE and len(d['ranks'])==2
    rows=[]
    for i,(s,r) in enumerate(zip(seeds,d['ranks'],strict=True)):
        path=root/'target20'/'search'/tag/f'{mode}-{s}.pt'
        assert r['seed']==s and digest(path)==r['record']
        rec=load(path)
        assert np.array_equal(rec['p'].numpy(),p)
        q=rec['q']
        assert fingerprint([rec['p'],q])==d['reference']['table']
        assert torch.equal(q,rec['draw_summary']['versions'][0])
        del rec
        a=inspect(root,tag,mode,s,r,p,q.numpy(),d['updates']*32,False)
        assert a['when'][0]==0 and len(a['terminal'])==r['raw_failures']
        rows.append(a)
    return rows


def terms(rows,tasks,lo,hi,prior):
    z=period(rows,tasks,lo,hi)
    mask=failures(rows,lo,hi,len(tasks))
    assert mask.sum()==z['slots']
    new=mask&~prior
    fresh=rows[0]['terminal'][:0]
    for r in rows:
        # Track failures from pre-window starts separately for the continuous cooldown.
        keep=(r['terminal']>=lo)&(r['terminal']<hi)&(r['birth']>=lo)
        fresh=np.concatenate((fresh,r['slot'][keep]))
    local=mark(fresh,len(tasks))
    assert not (local&~mask).any()
    z['novel']=mask_info(new,tasks)
    z['from_earlier_only']=int((new&~local).sum())
    z['repeated']=int((mask&prior).sum())
    z['per_10k']['novel']=float(new.sum()*10000./((hi-lo)*WIDTH*2))
    return z,mask|prior


def segment(root,tasks,p,name,n):
    d,proof=audit(name,n)
    seen,original=history(root,name,tasks)
    rows=rows_for(root,d,p,(68,69))
    ticks=32*n
    full,last=terms(rows,tasks,0,ticks,seen)
    assert np.array_equal(last,seen|bill(root,d,ticks))
    t=d['total']
    assert (t['steps'],t['completed'])==(ticks*WIDTH*2,sum(len(r['slots'])-WIDTH for r in rows))
    assert (full['paths'],full['roots'],full['safety'])==(t['failed'],t['unique_failed_starts'],t['safety'])
    np.testing.assert_allclose(full['mass'],np.asarray(t['weighted_by_task'])[:,2].sum(),rtol=1.e-10)
    edges=range(0,ticks+1,EPOCH) if n==7000 else [0,ticks]
    timeline=[]
    for start,end in zip(edges[:-1],edges[1:],strict=True):
        previous=mask_info(seen,tasks)
        item,seen=terms(rows,tasks,start,end,seen)
        if n==7000:
            item['prior']=previous
            item['through']=mask_info(seen,tasks)
        item['resolved']=complete(rows,tasks,start+int(start>0),end)
        timeline.append(item)
    assert np.array_equal(last,seen)
    assert full['novel']['total']==sum(v['novel']['total'] for v in timeline)
    assert all(full[k]==sum(v[k] for v in timeline) for k in ('paths','safety','timeout'))
    assert full['roots']<=sum(v['roots'] for v in timeline)
    return dict(method=name,history=original,source=proof,stem=d['stem'],steps=t['steps'],updates=n,
                full=full,windows=timeline,end=mask_info(seen,tasks))


def resolve(at,finish,where,moves,ticks,width=WIDTH):
    """Rebuild natural terminations, displacement and still-active paths by local reset ordinal."""
    n=len(at)
    assert ticks>=350 and at.ndim==finish.ndim==where.ndim==1 and len(finish)==len(where)
    assert at.dtype.kind in 'iu' and np.all(np.diff(at//width)>=0)
    assert at.min()==0 and at.max()<(ticks+1)*width and np.array_equal(np.sort(at[:width]),np.arange(width))
    assert moves.ndim==2 and moves.shape[1]==3 and moves.dtype.kind in 'iu'
    assert (np.diff(moves[:,0])>=0).all() and np.all((moves[:,0]>0)&(moves[:,0]<ticks)&(moves[:,0]%8==0))
    assert np.all((moves[:,1:]>=0)&(moves[:,1:]<width))
    assert np.all(np.diff(finish)>0) and np.all((finish>=0)&(finish<ticks*width))
    assert np.all((where>=0)&(where<n))
    edge=np.arange(ticks+2)
    birth=at//width
    bounds=np.searchsorted(birth,edge)
    forks=np.searchsorted(moves[:,0],edge)
    index=np.searchsorted(finish//width,edge)
    lane=at%width
    live=np.full(width,-1,np.int64)
    done=np.empty(n-width,np.int64)
    erased=np.zeros(n,np.bool_)
    copies=np.zeros(n,np.int8)
    assert bounds[1]==width
    for t in range(ticks):
        a,b,c=bounds[t:t+3]
        changed=lane[a:b]
        live[changed]=np.arange(a,b)
        if forks[t]<forks[t+1]:
            src,dst=moves[forks[t]:forks[t+1],1:].T
            assert len(np.unique(dst))==len(dst) and not np.isin(src,dst).any()
            roots=live[dst]
            assert not erased[roots].any() and (copies[roots]==0).all() and (birth[roots]<t).all()
            assert (birth[live[src]]<t).all()
            erased[roots]=True
            live[dst]=live[src]
            np.add.at(copies,live[src],1)
        active=lane[b:c]
        done[b-width:c-width]=live[active]
        bad=slice(index[t],index[t+1])
        if bad.start<bad.stop:
            ids=finish[bad]%width
            assert np.isin(ids,active).all() and np.array_equal(live[ids],where[bad])
    # The last reset is recorded but has no action in the observed interval.
    a,b=bounds[ticks:ticks+2]
    live[lane[a:b]]=np.arange(a,b)
    assert done.min()>=0 and live.min()>=0 and copies.max()<=3
    age=birth[width:]-birth[done]
    assert age.min()>=1 and age.max()<=350 and birth[live].min()>ticks-350
    natural=np.bincount(done,minlength=n).astype(np.int8)
    pending=np.bincount(live,minlength=n).astype(np.int8)
    assert int(erased.sum())==len(moves) and int(copies.sum())==len(moves)
    assert np.array_equal(natural+pending+erased,1+copies)
    assert (natural>=np.bincount(where,minlength=n)).all()
    assert not (pending[birth<=ticks-350]>0).any()
    return natural,erased,pending


def outcomes(root,d,rows):
    result=[]
    for s,r,x in zip(d['seeds'],d['ranks'],rows,strict=True):
        if d['arm']=='tree':
            loc=root/'target20'/'search'/d['stem']/f'pool-{s}.pt'
            assert digest(loc)==r['tape']
            tape=load(loc)
            assert tape['fields'][:3]==['tick','source','dest']
            moves=tape['moves'][:,:3].numpy().astype(np.int64)
            assert len(moves)==r['branches']['copies']
            del tape
        else:
            moves=np.empty((0,3),np.int64)
        out=resolve(x['at'],x['finish'],x['where'],moves,d['updates']*32)
        assert int(out[0].sum())==r['completed']
        result.append(out)
    return result


def coverage(rows,out,limits,prior,tasks):
    """Status 3 takes precedence over open paths, which take precedence over displacement."""
    mask=np.zeros(len(tasks),np.int8)
    bad=np.zeros(len(tasks),bool)
    counters=np.zeros(5,np.int64)
    losses=0
    for r,(ended,erased,pending),limit in zip(rows,out,limits,strict=True):
        assert 0<limit<=len(r['slots'])==len(ended)==len(erased)==len(pending)
        slots=r['slots'][:limit]
        natural=ended[:limit]>0
        cut=erased[:limit]
        open_=pending[:limit]>0
        assert np.all(natural|cut|open_) and not np.any(cut&(natural|open_))
        level=np.where(natural,3,np.where(open_,2,1)).astype(np.int8)
        np.maximum.at(mask,slots,level)
        v=r['where']<limit
        roots=np.unique(r['where'][v])
        assert natural[roots].all()
        bad[r['slot'][v]]=True
        counters+=[limit,natural.sum(),cut.sum(),(open_&~natural).sum(),len(roots)]
        losses+=int(v.sum())
    assert counters[0]==sum(limits)==counters[1:4].sum() and counters[4]<=counters[1]
    assert (mask[bad]==3).all()
    result=dict(zip(('draws','ended','displaced_only','pending_only','failed_roots'),map(int,counters),strict=True))
    result.update(failed_paths=losses,failed=mask_info(bad,tasks),novel=mask_info(bad&~prior,tasks),
                  status=np.bincount(mask,minlength=4).tolist())
    return result,mask,bad&~prior


def intersections(arms,tasks):
    """Disjoint Venn cells and the two peer statuses for each arm-only novel failure."""
    assert len(arms)==3
    combined=sum((1<<i)*novel.astype(np.int8) for i,(_,_,novel) in enumerate(arms))
    cells={}
    exclusive={}
    for k in range(1,8):
        key=''.join(c for i,c in enumerate(ABC) if k&(1<<i))
        cells[key]=mask_info(combined==k,tasks)
    for i,c in enumerate(ABC):
        peers=[j for j in range(3) if j!=i]
        selected=combined==(1<<i)
        u,v=(arms[j][1][selected] for j in peers)
        cross=np.bincount(4*u+v,minlength=16).reshape(4,4)
        assert cross.sum()==cells[c]['total']
        exclusive[c]=dict(others=[ABC[j] for j in peers],matrix=cross.tolist())
        assert sum(t['total'] for name,t in cells.items() if c in name)==arms[i][0]['novel']['total']
    return dict(arms={k:v[0] for k,v in zip(ABC,arms,strict=True)},cells=cells,
                exclusive=exclusive,union=mask_info(combined>0,tasks))


def compare(groups,tasks,prior,ticks):
    assert len(groups)==3
    sizes=[[len(r['slots']) for r in rows] for rows,_ in groups]
    limits=[min(int(np.searchsorted(rows[j]['when'],ticks-350,side='right')) for rows,_ in groups)
            for j in range(2)]
    assert min(limits)>0
    for rank,n in enumerate(limits):
        b,c=[rows[rank] for rows,_ in groups[1:]]
        assert np.array_equal(b['slots'][:n],c['slots'][:n])
        for rows,out in groups:
            assert (rows[rank]['when'][:n]<=ticks-350).all()
            assert not out[rank][2][:n].any()
    result={}
    for mode,ns in [('full',sizes),('common',[limits]*3)]:
        arms=[coverage(rows,out,x,prior,tasks) for (rows,out),x in zip(groups,ns,strict=True)]
        result[mode]=dict(limits=ns,**intersections(arms,tasks))
    # A slot seen only to fail in C was drawn and terminated in B.
    # One seen only to fail in B was drawn in C, possibly displaced in all occurrences.
    for arm in 'BC':
        other=result['common']['exclusive'][arm]
        assert other['others'][1] in 'BC'
        z=np.array(other['matrix'])
        assert not z[:,0:1].any() and not z[:,2].any()
        if arm=='C':
            assert not z[:,:3].any()
    return result


def trio(root,tasks,p,name,n):
    assert n in (40,1000) and name in ORIGINS
    lock=Path('finishParents65.json')
    entries=expand(json.loads(lock.read_bytes()))
    stem=[key for key in TRIALS if source(key)==name]
    assert [m[-1] for m in stem]==list('abc')
    e=entries[stem[0]]
    parent,proof=audit(name,7000)
    assert proof==e['audit'] and parent['stem']==e['job']
    assert [r['record'] for r in parent['ranks']]==e['records']
    initial,which=history(root,name,tasks)
    seen=initial|bill(root,parent,6*EPOCH)
    all_groups=[]
    reports={}
    for m in stem:
        cfg=entries[m]
        tag,arm=spec(m,n)
        f=Path(tag+'.json')
        d=json.loads(f.read_bytes())
        assert d['stem']==tag and d['method']==m and d['arm']==arm and d['source']==name
        assert d['anchors']==digest(lock) and d['log']==digest(f.with_suffix('.log'))
        assert d['risk']==e['risk'] and d['classifier']==e['model'] and d['start']==e['actor']
        assert d['table']==cfg['table']==d['reference']['table'] and d['ratio']==cfg['ratio']
        assert d['seeds']==[152,153] and d['updates']==n and not d['solver_faults'] and d['entropy']==0
        rows=rows_for(root,d,p,(152,153))
        outcomes_by_rank=outcomes(root,d,rows)
        all_groups.append((rows,outcomes_by_rank))
        y,after=terms(rows,tasks,0,n*32,seen)
        total=d['total']
        assert (y['paths'],y['roots'],y['safety'])==(total['failed'],total['unique_failed_starts'],total['safety'])
        assert total['steps']==n*32*WIDTH*2
        assert not y['from_earlier_only'] and np.array_equal(after,seen|bill(root,d,n*32))
        np.testing.assert_allclose(y['mass'],np.asarray(total['weighted_by_task'])[:,2].sum(),rtol=1.e-10)
        reports[m]=dict(source=digest(f),stem=tag,summary=y)
    comparison=compare(all_groups,tasks,seen,n*32)
    for c,m in zip(ABC,stem,strict=True):
        y=reports[m]['summary']
        r=comparison['full']['arms'][c]
        assert (r['failed_paths'],r['failed_roots'],r['failed']['total'],r['novel'])==(y['paths'],y['roots'],y['slots'],y['novel'])
    return dict(origin=name,history=which,parent=proof,anchor=digest(lock),updates=n,order=stem,
                inherited=mask_info(seen,tasks),reports=reports,status=list(LABELS),**comparison)


def main(root,code,n):
    tasks,_,p,_=inputs(root)
    if code<3:
        assert 0<=code and n in (60,7000)
        return segment(root,tasks,p,(*ORIGINS,BASE)[code],n)
    assert code in (3,4)
    return trio(root,tasks,p,ORIGINS[code-3],n)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),indent=2,allow_nan=False))
