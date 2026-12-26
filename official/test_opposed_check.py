"""CPU check for exact episode exits, simultaneous exits and unfinished final pairs."""
import numpy as np
import torch
from opposed_check import lifetimes,check_samples


def simulate():
    moves=np.array([[8,0,1],[8,2,3],[8,4,5],[32,6,1],[32,7,2],[56,8,9]])
    events={31:[1,2],39:[1,6],52:[4,5],63:[9]}
    stop=64
    pairs={}
    ledger=[]
    for k in range(stop):
        prev=len(pairs)
        rows=moves[moves[:,0]==k,1:]
        for a,b in rows:
            assert a not in pairs and b not in pairs.values()
            pairs[a]=b
        terminal=events.get(k,[])
        x=sum(a in terminal for a in pairs)
        y=sum(b in terminal for b in pairs.values())
        both=sum(a in terminal and b in terminal for a,b in pairs.items())
        total=len(pairs)
        pairs={a:b for a,b in pairs.items() if a not in terminal and b not in terminal}
        ledger.append((len(rows),total,x,y,both,total-len(pairs),len(pairs),prev if k%32==0 else 0))
    at=np.array([4096*(k+1)+j for k,done in events.items() for j in done])
    def lengths(at,ticks,t,lane):
        k=np.where(((at%4096)[None,:]==lane[:,None])&((at//4096)[None,:]>t[:,None]),
                   (at//4096)[None,:],ticks+1).min(1)
        return np.minimum(ticks,k)-t,k<=ticks
    table,e=lifetimes(at,stop,moves,lengths)
    np.testing.assert_array_equal(table,ledger)
    np.testing.assert_array_equal(e,[31,31,52,39,63,63])
    assert table[-1,6]==1 and table[-1,3]==1 and table[32,7]==1
    return moves,stop,e


def check_actions(moves,stop,e):
    from target_training import fingerprint
    torch.set_num_threads(2)
    g=torch.Generator().manual_seed(38)
    marks=set(range(32))|{32,33,63}
    trace=dict(before=[],after=[],actions=[])
    rows=[]
    for k in sorted(marks):
        p=torch.arange(4096)
        c=torch.zeros(4096,dtype=torch.bool)
        mu=torch.randn(4096,8,generator=g)
        sd=torch.ones_like(mu)*.42
        a=g.get_state()
        eps=torch.randn(4096,8,generator=g)
        b=g.get_state()
        z=eps.clone()
        for (t,i,j),last in zip(moves,e,strict=True):
            if t<=k<=last:
                p[i]=j
                p[j]=i
                c[j]=True
                z[j]=-eps[i]
        action=mu+sd*z
        logp=torch.distributions.Normal(mu,sd).log_prob(action).sum(-1)
        rows.append(dict(tick=k,partner=p,copy=c,mu=mu,sd=sd,action=action,
                         eps=eps,before=a,after=b,logp=logp))
        for key,v in zip(('before','after','actions'),(a,b,action)):
            trace[key].append(fingerprint([v]))
    assert check_samples(rows,moves,stop,e,trace)==80
    for i,field,idx in ((32,'partner',1),(8,'action',1),(0,'before',0),(10,'logp',3),(33,'copy',1)):
        q=rows[i][field]
        old=q[idx].clone()
        q[idx]=~q[idx] if q.dtype==torch.bool else q[idx]+1
        try:
            check_samples(rows,moves,stop,e,trace)
        except AssertionError:
            q[idx]=old
        else:
            raise AssertionError(field)


if __name__=='__main__':
    check_actions(*simulate())
    print('Counterpart lifetimes, final termination, paired state traces and five corruption cases verified')
