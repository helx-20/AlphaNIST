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
        z[j]=-eps[i]
        assert torch.equal(a,mu+sd*z)
        oracle=torch.distributions.Normal(mu,sd).log_prob(a).sum(-1)
        torch.testing.assert_close(row['logp'],oracle,rtol=2.e-6,atol=2.e-5)
        assert not torch.equal(row['before'],row['after'])
        if step<32:
            for name,key in [('before','before'),('after','after'),('action','actions')]:
                assert fingerprint([row[name]])==trace[key][step]
        mass+=len(j)
    return mass


def verify(folder,record,lines,trace):
    from state_risk import load,digest
    seed=trace['seed']
    path=folder/f'opposed-{seed}.pt'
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
    assert lines.count(f"OPPOSED {seed} {ticks} {n} {duration} {active} {q['error']}")==1
    return dict(seed=seed,record=digest(path),ticks=ticks,count=n,paired=duration,
                crossed=int(ledger[:,7].sum()),exits=stop,active=active,
                src_end=int(ledger[:,2].sum()),dst_end=int(ledger[:,3].sum()),
                both=int(ledger[:,4].sum()),snapshots=len(q['samples']),matched=matched,error=q['error'])
