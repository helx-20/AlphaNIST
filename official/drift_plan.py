"""Allocate diagnostic replay tickets without observing any future outcomes."""
import numpy as np

RULES=('uniform','wide','all_steps','equal','rank_budget','score_budget','linear_budget')
FIELDS=('arm','round','task','lane','ticket','ordinal','fan','pool_size','draw')
CLOCK=8
WARM=352
ROUNDS=96
COUNT=20
COPIES=2
HORIZON=350
LANES=2560
TICKS=WARM+CLOCK*(ROUNDS-1)+HORIZON
SEED=812500
SELECT=SEED+44000


def ranks(scores,ids,wide):
    """A natural source stream has unit weights and ample room for every request."""
    n=len(ids)
    order=ids[np.argsort(-scores[ids],kind='stable')]
    extra=np.zeros(len(scores),np.int16)
    if wide:
        extra[order[:n//10]]=1
        extra[order[:3*n//100]]=3
        extra[order[:n//100]]=7
        assert 2*extra.sum()+n//10<=n
    else:
        extra[order[:n//100]]=1
        extra[order[:n//400]]=3
        assert 4*extra.sum()+n//100<=n
    return extra


def rounded(scores,budget,*,linear=False):
    """Match a fixed quota by taking successive rounding thresholds, no outcomes."""
    cap=8 if linear else 4
    assert scores.ndim==1 and (scores>=0).all() and np.isfinite(scores).all()
    assert 0<=budget<=(cap-1)*len(scores)
    # Equality at a threshold is resolved by earlier tick, then lower lane,
    # then lower ordinal. Zero scores cannot receive a positive increment.
    boundary=np.arange(1,cap)+.5
    margin=scores.astype(np.float64)[:,None]/(boundary if linear else np.square(boundary))
    order=np.argsort(-margin.ravel(),kind='stable')
    if budget:
        assert margin.ravel()[order[budget-1]]>0
    pick=np.zeros_like(margin,dtype=bool)
    pick.ravel()[order[:budget]]=True
    assert np.all(pick[:,1:]<=pick[:,:-1])
    result=pick.sum(1).astype(np.int16)
    assert result.sum()==budget and (result<cap).all()
    return result


def draw(ids,extra,k,rng,all_tickets=False):
    """One row per issued ticket. A four-way fork contributes three tickets."""
    if extra is None:
        pool=ids
        ordinals=np.zeros(len(pool),int)
        fan=np.ones(len(pool),int)
    else:
        m=extra[ids].astype(int)
        assert (m>=0).all()
        pool=np.repeat(ids,m)
        ordinals=np.arange(1,len(pool)+1)-np.repeat(m.cumsum()-m,m)
        fan=1+extra[pool].astype(int)
    n=len(pool)
    if not n:
        return []
    order=np.arange(n) if all_tickets else np.concatenate([rng.permutation(n) for _ in range((k+n-1)//n)])[:k]
    times=np.bincount(order,minlength=n)
    assert times.max()-times.min()<=1
    return [(int(pool[i]),int(i),int(ordinals[i]),int(fan[i]),n,j) for j,i in enumerate(order)]


def plan(task,age,scores,*,count=COUNT,seed=SELECT):
    """All slots in a cell are ordered by physical lane. No outcome or action input."""
    assert task.ndim==2 and task.shape==age.shape and scores.shape==(*task.shape,2)
    assert task.dtype.kind in 'iu' and age.dtype.kind in 'iu' and len(task)>0
    assert (age>=0).all() and (age<HORIZON).all() and np.isin(task,range(5)).all()
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all() and count>0
    active=age>0
    pools=np.zeros((len(task),5,4),np.int32)
    ask=np.zeros((5,*task.shape),np.int16)
    wide,all_steps,equal,score,linear=ask
    for r in range(len(task)):
        for t in range(5):
            ids=np.flatnonzero(active[r]&(task[r]==t))
            pools[r,t,0]=len(ids)
            for out,j in [(wide,1),(all_steps,0),(equal,1)]:
                out[r]+=ranks(scores[r,:,j],ids,out is wide)
            pools[r,t,1:]=ask[:3,r][:,ids].sum(1)
            assert pools[r,t,2]==pools[r,t,3]
    for t in range(5):
        use=active&(task==t)
        budget=int(equal[use].sum())
        score[use]=rounded(scores[:,:,1][use],budget)
        linear[use]=rounded(scores[:,:,1][use],budget,linear=True)
    assert not ask[:,~active].any()
    rng=np.random.default_rng(seed)
    rows=[]
    for r in range(len(task)):
        for t in range(5):
            ids=np.flatnonzero(active[r]&(task[r]==t))
            for a,q in enumerate([None,wide,all_steps,equal,equal,score,linear]):
                if a<4 and pools[r,t].min()==0:
                    continue
                issued=draw(ids,None if q is None else q[r],count,rng,all_tickets=a>=4)
                rows.extend((a,r,t,*row) for row in issued)
    tickets=np.asarray(rows,dtype=np.int32).reshape(-1,len(FIELDS))
    sizes=np.bincount(tickets[:,0],minlength=len(RULES))
    assert (sizes[:4]==(pools.min(2)>0).sum()*count).all()
    assert (sizes[4:]==int(equal.sum())).all()
    return dict(pools=pools,assigned=ask,tickets=tickets)
