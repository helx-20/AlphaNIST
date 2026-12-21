"""Attribute observed safety coverage to original paths, first copies and later copies."""
from collections import Counter,defaultdict
import numpy as np
from matched import sha
from risk_coverage import FIELDS as COVERAGE
from state_risk import load
from tree_split import FIELDS


NAMES=('original','first_copy','later_copy')


def layout(x,end,slots,ticks):
    """Follow the source child at every later split. Each new copy starts one path."""
    t,age,parent,group,role=(x[:,i].astype(np.int32) for i in (0,2,4,5,6))
    parent-=1
    group-=1
    b=x[:,3]
    assert (parent<np.arange(len(x))).all()
    assert np.isin(role,(0,1,2)).all() and np.array_equal(role==2,b==2)
    branch=role!=2
    top=(role==0)&(parent<0)
    first=np.flatnonzero(top)
    assert (group[first]==first).all()
    # Label a root by the row of its first split, then compact for counting.
    top_index=np.cumsum(top,dtype=np.int32)-1
    root=top_index[group]
    stage=role.copy()
    stage[~branch]=-1
    assert (parent[~branch]<0).all()
    assert np.isin(b[parent>=0],(.25,.125,.0625)).all()
    # Each descendant has a strictly smaller b. Process parents first.
    for v in (.25,.125,.0625):
        ids=np.flatnonzero((parent>=0)&(b==v))
        up=parent[ids]
        assert (b[up]>v).all() and branch[up].all()
        assert np.array_equal(-end[up],t[ids])
        root[ids]=root[up]
        stage[ids]=np.where(role[ids]==0,stage[up],2)
    assert top[group[branch&(parent<0)]].all()
    assert np.array_equal(np.sort(parent[(role==0)&(parent>=0)]),np.flatnonzero(end<0))
    birth=t-age
    assert np.array_equal(birth[branch],birth[first][root[branch]])
    assert np.array_equal(slots[branch],slots[first][root[branch]])
    assert ((0<=birth)&(birth<t)).all()
    stop=np.where(end>0,end//2,np.where(end<0,-end,ticks))
    assert ((t<stop)&(stop<=ticks)&(stop-birth<=350)).all()
    assert ((end!=0)|(stop-birth<350)).all()
    mature=birth[first]+350<=ticks
    assert not (mature[root[branch]]&(end[branch]==0)).any()
    leaf=branch&(end>=0)
    src=leaf&(stage==0)
    assert np.array_equal(np.sort(root[src]),np.arange(len(first)))
    for j in range(3):
        assert ((stage==j)&leaf).sum()==((stage==j)&(top|(role==1))).sum()
    return root,stage,first,birth,stop,mature


def signatures(ids,birth,slots,stop,b,safety):
    """Match multisets of failed leaves. No reliance on lane id after a lane is recycled."""
    assert np.isin(b,(.5,.25,.125,.0625)).all()
    stamps=defaultdict(list)
    origin={}
    for i,t,k,e,w,y in zip(ids.tolist(),birth.tolist(),slots.tolist(),stop.tolist(),
                           (b*16).astype(int).tolist(),safety.tolist(),strict=True):
        assert origin.setdefault(i,(t,k))==(t,k)
        stamps[i].append((e,w,int(y)))
    return {i:(*origin[i],tuple(sorted(v))) for i,v in stamps.items()}


def match(physical,learner,earliest,hit):
    """Bounds on represented roots by earliest path, allowing indistinguishable fingerprints."""
    freq=Counter(physical.values())
    assert freq==Counter(learner.values())
    assert all(any(row[2] for row in learner[i][2]) for i in hit)
    selected=Counter(learner[i] for i in hit)
    groups=Counter((tag,earliest[r]) for r,tag in physical.items() if earliest[r]<3)
    lo,hi=[0]*3,[0]*3
    for (tag,j),n in groups.items():
        # Any k of N identical roots were admitted. Intersect that subset with n roots.
        k=selected[tag]
        lo[j]+=max(0,k+n-freq[tag])
        hi[j]+=min(k,n)
    assert sum(lo)<=len(hit)<=sum(hi)
    assert sum(groups.values())==int(np.count_nonzero(earliest<3))
    return dict(draw_roots=len(hit),colliding_roots=sum(n for n in freq.values() if n>1),
                lower=lo,upper=hi)


def one(x,end,safe,slots,ticks,rows,ratio,n):
    root,stage,first,birth,stop,mature=layout(x,end,slots,ticks)
    branch=stage>=0
    bad=branch&(end>0)&(end%2==1)
    unsafe=bad&safe
    earliest=np.full(len(first),3,dtype=np.int32)
    np.minimum.at(earliest,root[unsafe],stage[unsafe])
    src=(stage==0)&(end>=0)
    source=np.zeros(len(first),np.int8)
    source[root[src]]=np.where(end[src]==0,0,np.where(safe[src],1,np.where(bad[src],2,3)))
    assert np.array_equal(source==1,earliest==0)
    a=signatures(root[bad],birth[bad],slots[bad],stop[bad],x[bad,3],safe[bad])
    idx,reset,slot,flag,w,_,draw=rows.T
    b=w/ratio[slot.astype(int)]
    use=b<1
    d=signatures(reset[use].astype(int),reset[use].astype(int)//n,slot[use].astype(int),
                 idx[use].astype(int)//n+1,b[use],flag[use].astype(bool))
    hit=np.unique(reset[use&(flag==1)&(draw>0)].astype(int))
    bounds=match(a,d,earliest,hit)
    assert np.count_nonzero(earliest<3)==len(np.unique(reset[use&(flag==1)]))
    duration=stop-x[:,0].astype(np.int32)
    def cohort(eligible):
        out={}
        for j,key in enumerate(NAMES):
            mask=(stage==j)&eligible[root]
            fail=mask&unsafe
            new=(earliest==j)&eligible
            originals=np.bincount(source[new],minlength=4)
            out[key]=dict(paths=int((mask&(end>=0)).sum()),steps=int(duration[mask].sum()),
                          safety=int(fail.sum()),timeout=int((mask&bad&~safe).sum()),
                          still_active=int((mask&(end==0)).sum()),
                          roots_with_safety=len(np.unique(root[fail])),new_roots=int(new.sum()),
                          source_active=int(originals[0]),source_safety=int(originals[1]),
                          source_timeout=int(originals[2]),source_success=int(originals[3]))
        assert out['original']['paths']==int(eligible.sum())
        assert sum(k['new_roots'] for k in out.values())==int(((earliest<3)&eligible).sum())
        return out
    full=cohort(np.ones(len(first),bool))
    for j,key in enumerate(NAMES):
        full[key].update(draw_lower=bounds['lower'][j],draw_upper=bounds['upper'][j])
    return dict(all=full,mature=cohort(mature),colliding_roots=bounds['colliding_roots'],
                draw_roots=bounds['draw_roots'])


def report(folder,tree_paths,record):
    """Check both independent ledgers before merging ranks with disjoint reset ids."""
    records=[]
    forest=record['forest']
    e=record['exposure']
    c=e['coverage']
    for rank,seed in enumerate((66,67)):
        p=tree_paths[rank]
        q=folder/f'coverage-tree-{seed}.pt'
        assert sha(p)==forest['digests'][rank] and sha(q)==c['digests'][rank]
        a=load(p)
        log=load(q)
        states=load(folder/f'tree-{seed}.pt')
        assert a['rank']==rank and a['ticks']==log['ticks']==states['ticks']==record['updates']*32
        assert a['fields']==list(FIELDS) and log['fields']==list(COVERAGE)
        assert log['loss']==(record['reduction']=='loss') and log['n']==4096
        ratio=(states['p']/states['q']).float().double().numpy()
        records.append(one(a['rows'].numpy(),a['end'].numpy(),a['safety'].numpy(),
                           a['segment_slots'].numpy(),a['ticks'],log['rows'].numpy(),ratio,log['n']))
    def total(key):
        return sum(rec[key] for rec in records)
    out=dict(draw_roots=total('draw_roots'),colliding_roots=total('colliding_roots'))
    for label in ('all','mature'):
        out[label]={name:{k:sum(r[label][name][k] for r in records) for k in records[0][label][name]}
                    for name in NAMES}
    all_paths=out['all']
    counts=forest['counts']
    assert all_paths['original']['paths']==counts['roots']
    assert all_paths['first_copy']['paths']>=counts['roots']
    assert all_paths['first_copy']['paths']+all_paths['later_copy']['paths']==counts['copies']
    assert sum(d['safety'] for d in all_paths.values())==counts['branch_causes']['safety']
    assert sum(d['timeout'] for d in all_paths.values())==counts['branch_causes']['timeout']
    assert sum(d['new_roots'] for d in all_paths.values())==counts['branch_causes']['with_safety']
    assert sum(d['steps'] for d in all_paths.values())==forest['by_multiplier']['branch']['steps']
    assert sum(d['still_active'] for d in out['mature'].values())==0
    assert out['draw_roots']<=counts['branch_causes']['with_safety']
    assert sum(v['draw_lower'] for v in all_paths.values())<=out['draw_roots']
    assert sum(v['draw_upper'] for v in all_paths.values())>=out['draw_roots']
    if record['reduction']=='draw':
        assert e['safety_by_lineage']['split']['used_roots']==out['draw_roots']
    return out
