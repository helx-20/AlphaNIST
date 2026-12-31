"""Equal row budgets, cached 32-step targets and three different sampling units."""
from itertools import permutations
import numpy as np
from pick_select import proportional

ARMS=('R','W','E','S')
LENGTH=dict(R=32,W=32,E=8,S=1)
SEED=171185000


def schedule(part):
    assert part in ('pilot','formal')
    return range(1184998,1185000) if part=='pilot' else range(1185000,1185096)


def serial(i):
    assert any(i in schedule(r) for r in ('pilot','formal'))
    return i-1185000+89800


def sequence(i):
    serial(i)
    return tuple(permutations(ARMS))[i%24]


def systematic(q,order,offset):
    assert q.shape==order.shape and len(q)%4==0 and 0<=offset<1
    assert np.isfinite(q).all() and q.min()>=.125 and q.max()<=1
    n=len(q)//4
    c=q[order].cumsum(dtype=np.longdouble)
    assert abs(c[-1]-n)<1.e-8
    c[-1]=n
    y=order[np.searchsorted(c,np.arange(n,dtype=np.longdouble)+offset,side='right')]
    assert len(y)==len(np.unique(y))==n
    return y


def layout(x,i,r):
    # Each row has a fixed pre-selection weight and raw advantage.
    assert r in (0,1) and x.shape[1:]==(32,3) and len(x)%4==0
    assert x.dtype==np.float32 and np.isfinite(x).all()
    w=x[:,:,0].astype(np.float64).ravel()
    adv=x[:,:,1].astype(np.float64).ravel()
    f=x[:,:,2].ravel()
    assert 0<w.min()<=w.max()<2.79 and np.logical_or(f==0,f==1).all()
    diff=adv-adv.mean()
    rng=np.random.default_rng(SEED+4*serial(i)+r)
    u=float(rng.random())
    order={t:rng.permutation(len(w)//t) for t in (32,8,1)}
    take={}
    for tag,t in LENGTH.items():
        b=w.reshape(-1,t)
        e=(diff*diff).reshape(-1,t).sum(1)
        score=b.mean(1)*np.sqrt(e)
        lower=np.maximum(.125,b.max(1)/11.16)
        if tag=='R':
            q=np.full(len(b),.25)
        else:
            score[score==0.]=1.e-15
            q=proportional(score,lower)
        assert abs(q.sum()-len(b)//4)<1.e-8 and (q>=lower).all() and (q<=1).all()
        ids=systematic(q,order[t],u)
        rows=(t*ids[:,None]+np.arange(t)).ravel()
        assert len(rows)==len(w)//4 and len(np.unique(rows))==len(rows)
        assert (rows.reshape(-1,t)[:,-1]//32==rows.reshape(-1,t)[:,0]//32).all()
        gain=np.repeat(.25/q,t)
        assert np.max(gain*w)<=2.7900000001 and np.max(abs(gain*np.repeat(q,t)-.25))<1.e-14
        y=(w[rows]*gain[rows]).astype(np.float32)
        if tag=='R':
            assert np.array_equal(w[rows],y)
        # A common rowwise second-moment proxy under fixed normalization, no cross terms.
        z=(w*diff)**2
        pred=float((gain*z).sum()/z.sum()) if z.sum()>0 else 1.
        take[tag]=(rows,y,dict(qmin=float(q.min()),qmax=float(q.max()),length=t,
                               expected_fail=float(np.sum(q*f.reshape(-1,t).sum(1))),
                               mean_inclusion=float(q.mean()),source_columns=int(len(np.unique(rows//32))),
                               saturated=int((q==1).sum()),predicted=pred))
    return take,u


def unpack(st,draw,pool,indices,weight):
    import torch
    assert pool.t==32 and pool.count==4 and st.step==0 and draw.loss
    assert indices.shape==weight.shape==(32*pool.n,) and weight.dtype==np.float32
    ix=torch.as_tensor(indices,dtype=torch.long,device='cpu')
    assert len(ix.unique())==len(ix) and ix.min()>=0 and ix.max()<4*len(ix)
    for k,x in pool.entries(st,draw):
        original=pool.bank[k]
        assert original.shape[:2]==(4*pool.n,32)
        dest=original.flatten(0,1).index_select(0,ix).reshape(pool.n,32,*original.shape[2:])
        x.copy_(dest.transpose(0,1).to(x.device))
    raw=st.returns-st.values
    st.advantages.copy_((raw-raw.mean())/(raw.std()+1.e-8))
    before=draw.weights.cpu().double()
    draw.weights.copy_(torch.from_numpy(weight).reshape(pool.n,32).T.to(draw.weights))
    assert torch.isfinite(draw.weights).all() and 0.<draw.weights.min()<=draw.weights.max()<2.8
    draw.cursor=st.step=32
    return before
