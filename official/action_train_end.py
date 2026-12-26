"""Find both natural endpoints of each training fork. This reads existing training records only."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

W=4096
MARGIN=350
ARMS=('warnbase','warntail','warnloss','warnpair')
LEFT=(8,16,24,32)
FIELDS=('pairs','closed2','closed1','open2','different_closed','source_steps','copy_steps',
        'absolute_difference','squared_difference','absolute_bonus','base_absolute','base_squared',
        'bonus_squared','sign_reversals','prefix_positive','prefix_negative','prefix_zero')
INTEGER=(*FIELDS[:7],*FIELDS[13:])
TALLY=('decided_rows','paired_steps','tail_steps','finished','different_final','cross_block',
       'partial_rows','partial_pairs','partial_decided','partial_different','full','full_flips',
       'visible','one_open','two_open','fully_closed','one_closed','none_closed',
       'first_eight','prefix_flip','lived_eight','late_flip')
TASKS=('large_gear','square16','square12','round8','RJ45')
RESULT=('clean','safety','timeout')
RECORD='1+p*(1-p)'


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):
            h.update(data)
    return h.hexdigest()


def find(sorted_values,query):
    i=np.searchsorted(sorted_values,query)
    assert (i<len(sorted_values)).all() and np.array_equal(sorted_values[i],query)
    return i


def endpoints(at,moves,failed,ticks,slots,tasks):
    """Use a strict later reset. Rows in failed use zero-based terminal action indices."""
    assert at.ndim==1 and at.shape==slots.shape
    assert len(at)>=W and np.array_equal(at[:W],np.arange(W))
    assert at[-1]<(ticks+1)*W and (np.diff(at)>0).all()
    assert moves.shape[1]==11 and failed.shape[1]==7
    t,i,j,_,root,slot,drop,age=moves[:,:8].astype(np.int64).T
    assert (t>=age).all() and (t<ticks).all() and not (t%8).any() and np.all(np.diff(t)>=0)
    assert np.all((i>=0)&(j>=0)&(i<W)&(j<W)&(i!=j))
    assert np.array_equal(root,(t-age)*W+i) and np.all((age>=8)&(age<=128))
    src=find(at,root)
    cpy=find(at,t*W+j)
    assert len(np.unique(np.r_[src,cpy]))==2*len(t)
    assert np.array_equal(slots[src],slot) and np.array_equal(slots[cpy],drop)
    assert np.all((0<=slot)&(slot<len(tasks)))
    # Integer keys ordered by lane, then reset time.
    span=ticks+2
    resets=np.sort((at%W)*span+at//W)
    resets=np.r_[resets,W*span]
    k,roots,ids,unsafe=failed[:,:4].astype(np.int64).T
    assert np.array_equal(failed[:,:4],np.c_[k,roots,ids,unsafe])
    assert len(np.unique(k))==len(k) and np.all((unsafe==0)|(unsafe==1))
    assert np.all((k>=0)&(k<W*ticks))
    fi=find(at,roots)
    assert np.array_equal(ids,slots[fi])
    assert not np.isin(fi,cpy).any()
    find(at,k+W)
    order=np.argsort(k)
    fk=np.r_[k[order],W*ticks]
    def one(lane,birth):
        p=np.searchsorted(resets,lane*span+birth,side='right')
        z=resets[p]
        known=z//span==lane
        end=np.where(known,z%span,ticks)
        duration=end-t
        assert (duration>0).all() and (duration+age<=MARGIN).all()
        assert np.all(known|(t>ticks-MARGIN))
        last=(end-1)*W+lane
        loc=np.searchsorted(fk,last)
        hit=known&(fk[loc]==last)
        q=order[loc[hit]]
        assert np.array_equal(roots[q],root[hit]) and np.array_equal(ids[q],slot[hit])
        assert np.array_equal(k[q],last[hit])
        y=np.where(known,0,-1)
        y[hit]=2-unsafe[q]
        return duration,y,q
    a,x,u=one(i,t-age)
    b,y,v=one(j,t)
    sel=np.r_[u,v]
    assert len(np.unique(sel))==len(sel)
    assert np.array_equal(np.sort(sel),np.flatnonzero(np.isin(roots,root)))
    weight=moves[:,8].astype(np.int32).view(np.float32)
    assert np.isfinite(weight).all() and np.all((weight>0)&(weight<2.0971))
    for ix,lab in ((u,x),(v,y)):
        np.testing.assert_array_equal(failed[ix,4],weight[lab>0]*.5)
    return t,a,b,x,y,tasks[slot]


def flags(t,a,b,x,y,ticks):
    r=32-t%32
    closed_a=(x>=0)&(a<=r)
    closed_b=(y>=0)&(b<=r)
    d=closed_a.astype(int)+closed_b
    known=(x>=0)&(y>=0)
    flip=known&((x==0)^(y==0))
    visible=(d==2)&flip
    n,m=np.minimum(a,8),np.minimum(b,8)
    h=np.minimum(a,b)
    full=t<=ticks-MARGIN
    assert np.all(known[full])
    z=dict(pairs=np.ones_like(a),closed2=d==2,closed1=d==1,open2=d==0,
           different_closed=visible,source_steps=n,copy_steps=m,
           decided_rows=(n+m)*visible,paired_steps=h,tail_steps=np.maximum(0,h-8),
           finished=known,different_final=flip,cross_block=(h-1+t%32)//32,
           partial_rows=(n+m)*visible*~full,partial_pairs=~full,
           partial_decided=visible&~full,partial_different=flip&~full,
           full=full,full_flips=full&flip,visible=full&visible,
           one_open=full&flip&(d==1),two_open=full&flip&(d==0),
           fully_closed=full&(d==2),one_closed=full&(d==1),none_closed=full&(d==0),
           first_eight=full&(h<=8),prefix_flip=full&flip&(h<=8),
           lived_eight=full&(h>8),late_flip=full&flip&(h>8))
    assert set(z)==set((*FIELDS[:7],*TALLY))
    return z


def check_sum(g,bonus):
    for f,v in g.items():
        assert np.isfinite(v) and v>=0
        if f in INTEGER+TALLY:
            assert int(v)==v
    assert g['pairs']==g['closed2']+g['closed1']+g['open2']
    n=g['source_steps']+g['copy_steps']
    assert n==sum(g[k] for k in FIELDS[14:]) and g['sign_reversals']<=n
    assert g['different_closed']<=g['closed2']
    assert g['full']+g['partial_pairs']==g['pairs']
    assert g['full']==g['first_eight']+g['lived_eight']==g['fully_closed']+g['one_closed']+g['none_closed']
    assert g['full_flips']==g['visible']+g['one_open']+g['two_open']==g['prefix_flip']+g['late_flip']
    assert g['full_flips']+g['partial_different']==g['different_final']<=g['finished']<=g['pairs']
    assert g['visible']+g['partial_decided']==g['different_closed']
    assert g['visible']<=g['fully_closed'] and g['one_open']<=g['one_closed'] and g['two_open']<=g['none_closed']
    assert 2*g['different_closed']<=g['decided_rows']<=16*g['different_closed']
    assert g['tail_steps']<=g['paired_steps']
    eps=1.e-6*max(1,g['pairs'])
    assert g['different_closed']-eps<=g['squared_difference']<=g['absolute_difference']+eps
    assert g['absolute_difference']<=g['pairs']-g['closed2']+g['different_closed']+eps
    if bonus:
        for k,f,b in (('absolute_bonus','absolute_difference',4),('bonus_squared','squared_difference',16)):
            # A fully observed mismatch contributes b for every affected prefix row.
            e=g[k]/b-g['decided_rows']
            rem=g[f]-g['different_closed']
            assert 2*rem-20*eps<=e<=16*rem+20*eps
    else:
        assert g['absolute_bonus']==g['bonus_squared']==g['sign_reversals']==0


def sums(x,mask):
    return {k:int(v[mask].sum()) for k,v in x.items()}


def rank(folder,tag,n,r,p):
    import torch
    seed=r['seed']
    assert seed==p['seed'] and r['steps']==W*n*32 and p['ticks']==n*32
    def take(file,h):
        path=folder/f'{file}-{seed}.pt'
        assert digest(path)==h
        return torch.load(path,map_location='cpu',weights_only=True)
    tree=take('tree',r['record'])
    assert tree['seed']==seed and tree['ticks']==n*32
    at,slots=tree['draw_summary']['resets'].numpy().astype(np.int64).T
    assert len(at)==r['total_draws']
    tasks=tree['slots']['cells'].numpy()%5
    assert tasks.shape==(262144,)
    del tree
    rows=take('coverage-tree',r['coverage'])
    assert rows['fields'][:5]==['index','root','slot','safety','weight']
    fail=rows['rows'].numpy()
    assert len(fail)==r['raw_failures'] and fail[:,3].sum()==r['safety']
    tape=take('pool',r['tape'])
    assert tape['seed']==seed
    moves=tape['moves'].numpy()
    del tape
    assert len(moves)==r['branches']['copies']==p['count']
    t,a,b,x,y,task=endpoints(at,moves,fail,n*32,slots,tasks)
    del moves,at,slots
    ticks=n*32
    z=flags(t,a,b,x,y,ticks)
    assert p['paired']==int(z['paired_steps'].sum()) and p['crossed']==int(z['cross_block'].sum())
    aa=(x>=0)&(a<=b)
    bb=(y>=0)&(b<=a)
    for k,mask in [('exits',aa|bb),('src_end',aa),('dst_end',bb),('both',aa&bb),('active',~(aa|bb))]:
        assert p[k]==int(mask.sum())
    s=p['contrast']
    assert s['tag']==tag and s['shared']==(tag in ARMS[1::2]) and s['bonus']==(tag in ARMS[2:])
    assert s['beta']==4 and 0<=p['error']<2.e-5
    groups={}
    for left in LEFT:
        g=s['groups'][str(left)]
        assert set(g)==set(FIELDS)
        check=sums(z,(32-t%32)==left)
        assert all(g[k]==check[k] for k in FIELDS[:7])
        h={**g,**check}
        check_sum(h,s['bonus'])
        groups[str(left)]=h
    full=z['full']
    # Each cell counts one pair. The last 350 steps are excluded by split time, never by outcome.
    q=(task[full].astype(np.int64)*3+x[full])*3+y[full]
    table=np.bincount(q,minlength=45).reshape(5,3,3)
    assert np.bincount(task.astype(np.int64),minlength=5).tolist()==r['branches']['by_task']
    by_task=[]
    for i,row in enumerate(table):
        w=sums(z,task==i)
        assert row.sum()==w['full'] and row[0,1:].sum()+row[1:,0].sum()==w['full_flips']
        by_task.append(w)
    for k in z:
        assert sum(w[k] for w in by_task)==sum(g[k] for g in groups.values())
    return dict(seed=seed,groups=groups,by_task=by_task,table=table.tolist(),
                noise_steps=int(z['tail_steps'].sum()) if s['shared'] else 0)


def verify(r,tag,first,n):
    assert first in (74,76) and n in (36,4000) and tag in ARMS
    k=72 if first==74 else 76
    assert r['stem']==f'Renew{tag.capitalize()}S{first}U{n}' and r['age']==1000*k+n
    assert r['method']=='growtree' and r['arm']=='tree' and r['limit']==40
    assert r['updates']==r['entropy_on']==n and r['entropy_off']==r['solver_faults']==0
    assert r['parent']==r['start'] and r['ranking']==RECORD
    assert r['ticks']==n*32 and r['total']['steps']==2*n*32*W
    assert r['model']['optimizer_steps']==(r['age']+1)*20
    assert r['total']['failed']==sum(x['raw_failures'] for x in r['ranks'])
    assert r['total']['safety']==sum(x['safety'] for x in r['ranks'])
    assert [v['at'] for v in r['changes']]==[512 if n==36 else 64000,n*32]
    assert [u['seed'] for u in r['ranks']]==[u['seed'] for u in r['pairing']]==[first,first+1]
    for p in r['pairing']:
        c=p['contrast']
        assert c['tag']==tag and c['shared']==(tag in ARMS[1::2]) and c['bonus']==(tag in ARMS[2:])
        assert sum(g['pairs'] for g in c['groups'].values())==p['count']
        assert set(c['groups'])==set(map(str,LEFT))
        assert c['examples']==([0,1,15,35] if n==36 else [0,1,15,1999,2000,3999])
        assert p['exits']+p['active']==p['count']
        assert p['src_end']+p['dst_end']-p['both']==p['exits']
    return k


def run(root,first,n):
    import torch
    torch.set_num_threads(2)
    bundle={}
    for tag in ARMS:
        name=f'Renew{tag.capitalize()}S{first}U{n}'
        f=Path(name+'.json')
        r=json.loads(f.read_bytes())
        verify(r,tag,first,n)
        assert digest(f.with_suffix('.log'))==r['log'] and f.with_suffix('.out').read_text().splitlines()[-1]=='DONE'
        if first==76:
            prev=Path(f'Renew{tag.capitalize()}S74U4000.json')
            a=json.loads(prev.read_bytes())
            verify(a,tag,74,4000)
            assert r['parent']==a['model']['sha'] and r['initial_lr']==a['lr']
        folder=root/'target20'/'search'/name
        rows=[rank(folder,tag,n,v,p) for v,p in zip(r['ranks'],r['pairing'],strict=True)]
        bundle[tag]=dict(stem=name,proof=digest(f),parent=r['parent'],model=r['model']['sha'],ranks=rows)
    assert len({v['model'] for v in bundle.values()})==4
    assert len({v['parent'] for v in bundle.values()})==(1 if first==74 else 4)
    return dict(code=digest(Path(__file__)),first=first,updates=n,margin=MARGIN,
                tasks=TASKS,labels=RESULT,groups=bundle)


if __name__=='__main__':
    assert len(sys.argv)==4
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),indent=1,allow_nan=False))
