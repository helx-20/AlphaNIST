"""Rebuild each lifetime from chronological resets, including a terminal reset at the last tick."""
import numpy as np
import torch
from target_training import fingerprint


def lifetimes(at,ticks,moves,interval=None):
    if interval is None:
        from renew_check import lengths
    else:
        lengths=interval
    t,src,dst=moves.T[:3]
    assert t.min()>=8 and t.max()<ticks and not (t%8).any()
    assert (src!=dst).all() and np.array_equal(t,np.sort(t))
    a,ak=lengths(at,ticks,t,src)
    b,bk=lengths(at,ticks,t,dst)
    d=np.minimum(a,b)
    e=t+d-1
    x,y=ak&(a==d),bk&(b==d)
    assert ((x|y)|(e==ticks-1)).all()
    new=np.bincount(t,minlength=ticks)
    sa,sb,both,closed=[np.bincount(e[m],minlength=ticks) for m in (x,y,x&y,x|y)]
    remaining=(new-closed).cumsum()
    live=remaining+closed
    assert live.sum()==d.sum() and 0<=remaining.min() and live.max()<=2048
    cross=np.where(np.arange(ticks)%32==0,live-new,0)
    return np.column_stack((new,live,sa,sb,both,closed,remaining,cross)),e


def check_samples(rows,moves,ticks,e,trace):
    marks=set(range(32))|{32,33,63,64,511,512,63999,64000,64008,ticks-1}
    assert [row['tick'] for row in rows]==sorted(k for k in marks if k<ticks)
    mass=0
    for row in rows:
        step=row['tick']
        alive=(moves[:,0]<=step)&(step<=e)
        i,j=moves[alive].T[1:3]
        n=4096
        p=np.arange(n)
        p[i],p[j]=j,i
        c=np.zeros(n,bool)
        c[j]=True
        assert len(np.unique(np.r_[i,j]))==2*len(j)
        np.testing.assert_array_equal(row['partner'].numpy(),p)
        np.testing.assert_array_equal(row['copy'].numpy(),c)
        mu,sd,eps,a=[row[k] for k in ('mu','sd','eps','action')]
        assert mu.shape==sd.shape==eps.shape==a.shape==(n,8) and (sd>0).all()
        z=eps.clone()
        from renew_plan import TAG
        from action_signal import ARMS
        mask=np.zeros(n,bool)
        if ARMS[TAG][0]:
            tail=step-moves[alive,0]>=8
            mask[j[tail]]=True
            z[j[tail]]=eps[i[tail]]
        np.testing.assert_array_equal(mask,row['shared'].numpy())
        assert torch.equal(a,mu+sd*z)
        oracle=torch.distributions.Normal(mu,sd).log_prob(a).sum(-1)
        torch.testing.assert_close(row['logp'],oracle,rtol=2.e-6,atol=2.e-5)
        assert not torch.equal(row['before'],row['after'])
        if step<32:
            for name,key in [('before','before'),('after','after'),('action','actions')]:
                assert fingerprint([row[name]])==trace[key][step]
        mass+=len(j)
    return mass


def signal(s,moves,ticks,at,interval):
    from action_signal import ARMS,BETA,FIELDS
    from renew_plan import TAG
    assert s['tag']==TAG and ARMS[TAG]==(s['shared'],s['bonus']) and s['beta']==BETA
    x=s['rows'].numpy()
    assert x.shape==(ticks//32,4,len(FIELDS)) and s['columns']==FIELDS
    assert np.isfinite(x).all() and x.min()>=0
    t,i,j=moves.T[:3]
    a,ak=interval(at,ticks,t,i)
    b,bk=interval(at,ticks,t,j)
    r=32-t%32
    count=(ak&(a<=r)).astype(int)+(bk&(b<=r)).astype(int)
    for col,w in [(0,None),(1,count==2),(2,count==1),(3,count==0),(5,np.minimum(8,a)),(6,np.minimum(8,b))]:
        np.testing.assert_array_equal(x[:,:,col].ravel(),np.bincount(t//8,weights=w,minlength=ticks//8))
    assert (x[:,:,4]<=x[:,:,1]).all()
    assert (x[:,:,8]<=x[:,:,7]+1e-4).all() and (x[:,:,7]<=x[:,:,0]+1e-4).all()
    assert (x[:,:,13]<=x[:,:,5]+x[:,:,6]).all()
    np.testing.assert_array_equal(x[:,:,14:17].sum(2),x[:,:,5:7].sum(2))
    if not s['bonus']:
        assert not x[:,:,[9,12,13]].any()
    else:
        assert x[:,:,9].sum()>0 and (x[:,:,9]<=BETA*16*x[:,:,7]+.001).all()
        assert (x[:,:,12]<=BETA**2*16*x[:,:,8]+.001).all()
    asked=sorted({v for v in (0,1,15,1999,2000,ticks//32-1) if v<ticks//32})
    assert [ex['block'] for ex in s['examples']]==asked
    for ex in s['examples']:
        block=ex['block']
        before=ex['before'].clone()
        mark=ex['mark']
        u=ex['u']
        assert before.shape==(32,4096,1) and mark.shape==(32,4096)
        assert mark.min()>=-1 and mark.max()<=1 and u.shape==(4096,) and u.min()>=0 and u.max()<=1
        assert set(ex['lanes'])==set((t[t//32==block]%32).tolist())
        for start,pair in ex['lanes'].items():
            which=t==32*block+start
            np.testing.assert_array_equal(pair.numpy(),moves[which,1:3])
            counts=[0,0,0]
            wrong=0
            for left,right in pair.tolist():
                def value(lane):
                    stop=next((h for h in range(start,32) if mark[h,lane]>=0),None)
                    if stop is None:
                        return float(u[lane]),8,False
                    return float(mark[stop,lane]),min(8,stop-start+1),True
                p,na,da=value(left)
                q,nb,db=value(right)
                counts[2-int(da)-int(db)]+=1
                wrong+=int(da and db and p!=q)
                if s['bonus']:
                    delta=BETA*(p-q)
                    before[start:start+na,left]+=delta
                    before[start:start+nb,right]-=delta
            np.testing.assert_array_equal(x[block,start//8,1:5],[*counts,wrong])
        torch.testing.assert_close(before,ex['after'],rtol=1e-6,atol=1e-6)
    return dict(tag=TAG,shared=s['shared'],bonus=s['bonus'],beta=s['beta'],examples=asked,
                groups={str(32-8*k):dict(zip(FIELDS,row.tolist())) for k,row in enumerate(x.sum(0))})


def advice(q):
    from focus_live import ARMS,LINEAR,BUNDLE,SCALE,FIELDS
    from renew_plan import TAG
    s=q['advice']
    assert TAG in ARMS and s['tag']==TAG and s['bundle']==BUNDLE and s['scale']==SCALE
    assert s['fields']==FIELDS and s['active']==(TAG in LINEAR)
    live=s['active']
    count=q['ticks']//32
    x=s['rows']
    assert x.shape==(count,len(FIELDS)) and torch.isfinite(x).all()
    if not live:
        assert not x.any()
    else:
        n=32*4096
        assert (x[:,0]==n).all() and (x[:,1:5]>=0).all() and (x[:,6]>=0).all()
        assert (x[:,1]+x[:,2]<=n).all() and (x[:,3]<=n).all()
        assert (x[:,4]<=n/16.+1.e-8).all() and (x[:,4]>=x[:,3]/16.-1.e-8).all()
        assert (x[:,6]>0).all() and (x[:,7]**2<=x[:,6]*x[:,8]+1.e-7).all()
        assert (x[:,9]>=0).all() and (x[:,9]<=n).all()
    expected=sorted(v for v in {0,1,15,count-1,1999,2000} if v<count)
    assert [v['index'] for v in s['examples']]==expected
    calls={z['tick']:z for z in q['samples']}
    total=0
    for example,old in zip(s['examples'],q['contrast']['examples'],strict=True):
        b=example['index']
        assert b==old['block'] and torch.equal(example['before'],old['after'][:,:128,0])
        end=example['before'].clone()
        items=example['items']
        assert len(items)==(32 if live else 0)
        for index,r in enumerate(items):
            t=b*32+index
            assert r['tick']==t
            age,task=r['age'],r['task']
            assert ((age>=0)&(age<350)&(task>=0)&(task<5)).all()
            assert r['policy'].shape==(128,150) and r['hazard'].shape==(128,2)
            assert all(torch.isfinite(y).all() for y in r.values() if torch.is_tensor(y))
            eps=r['eps']
            v=r['b']*128.
            assert eps.shape==v.shape==(128,8)
            u=v*(.25/torch.linalg.vector_norm(v,dim=1).clamp_min(.25))[:,None]
            torch.testing.assert_close(u,r['u'],rtol=1.e-11,atol=1.e-12)
            h=(u*eps.double()).sum(1)
            torch.testing.assert_close(h,r['h'],rtol=1.e-11,atol=1.e-12)
            if t in calls:
                for k in ['eps','mu']:
                    assert torch.equal(calls[t][k][:128],r[k])
                total+=128
            end[index]+=r['h'].float()
        assert torch.equal(end,example['after'])
    assert (total>0)==live
    return dict(active=live,examples=expected,checked=total,bundle=BUNDLE,
                sums=dict(zip(FIELDS,x.sum(0).tolist())))


def verify(folder,record,lines,trace):
    from renew_check import lengths
    from state_risk import load,digest
    seed=trace['seed']
    path=folder/f'action-{seed}.pt'
    q=load(path)
    assert q['lanes']==4096 and q['seed']==record['seed']==seed
    ticks=record['ticks']
    assert ticks==q['ticks'] and ticks%32==0
    assert q['fields']==('birth','live','src_end','dst_end','together','exit','remaining','cross_block')
    assert 0<=q['error']<2.e-5
    at=record['draw_summary']['resets'][:,0].numpy().astype(np.int64)
    moves=load(folder/f'pool-{seed}.pt')['moves'].numpy().astype(np.int64)
    ledger,e=lifetimes(at,ticks,moves)
    assert q['ledger'].dtype==torch.long
    np.testing.assert_array_equal(q['ledger'].numpy(),ledger)
    matched=check_samples(q['samples'],moves,ticks,e,trace)
    assert matched>0
    n=len(moves)
    active=int(ledger[-1,6])
    duration=int(ledger[:,1].sum())
    stop=int(ledger[:,5].sum())
    assert n==stop+active
    assert lines.count(f"ACTION_PAIR {seed} {ticks} {n} {duration} {active} {q['error']}")==1
    summary=signal(q['contrast'],moves,ticks,at,lengths)
    return dict(seed=seed,record=digest(path),contrast=summary,advice=advice(q),ticks=ticks,count=n,paired=duration,
                crossed=int(ledger[:,7].sum()),exits=stop,active=active,
                src_end=int(ledger[:,2].sum()),dst_end=int(ledger[:,3].sum()),
                both=int(ledger[:,4].sum()),snapshots=len(q['samples']),matched=matched,error=q['error'])
