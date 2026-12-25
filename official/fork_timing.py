"""Exact retiming bounds and a one-clock holdout rule for frozen candidate streams."""
from typing import NamedTuple
import numpy as np
from scipy.optimize import linear_sum_assignment


class Panel(NamedTuple):
    ids: np.ndarray         # permanent opening ID, in stable lane order
    age: np.ndarray
    score: np.ndarray
    legal: np.ndarray       # membership before any nominations in this window
    cap: int


def ordered(score,allow):
    i=np.flatnonzero(allow & (score>0.))
    return i[np.argsort(-score[i],kind='stable')]


def pick(blocks,delay=None):
    used=set()
    result=[]
    for i,x in enumerate(blocks):
        allow=x.legal.copy()
        if used:
            allow &= ~np.isin(x.ids,np.fromiter(used,dtype=np.int64))
        raw=ordered(x.score,allow)
        chosen=raw[:x.cap]
        if delay is not None and i+1<len(blocks) and len(raw) and x.cap:
            bins=features(x,raw)
            priority=x.score[raw]-delay[bins]
            # Break ties in lane order even when two distinct raw scores collapse.
            adj=np.zeros_like(x.score)
            adj[raw]=priority
            chosen=ordered(adj,allow)[:x.cap]
        used.update(x.ids[chosen].tolist())
        result.append(chosen)
    assert len(used)==sum(map(len,result))
    return result


def total(blocks,picks):
    return np.array([x.score[p].sum() for x,p in zip(blocks,picks,strict=True)],dtype=float)


def bound(blocks,cap,fixed=None,fill=False):
    """Maximize positive score. Return selected opening IDs at each clock."""
    assert len(blocks)==len(cap) and all(0<=k<=x.cap for k,x in zip(cap,blocks))
    budget=int(sum(cap))
    if fixed is not None:
        assert len(fixed)==len(set(fixed))<=budget
        assert not fill or len(fixed)==budget
    if not budget or (fixed is not None and not len(fixed)):
        return 0.,[[] for _ in blocks]
    if fixed is not None:
        ids=np.array(sorted(fixed),dtype=np.int64)
        candidates=[np.flatnonzero(x.legal & (x.score>0.) & np.isin(x.ids,ids)) for x in blocks]
    else:
        candidates=[ordered(x.score,x.legal)[:budget] if k else np.empty(0,np.int64)
                    for x,k in zip(blocks,cap)]
        ids=np.unique(np.concatenate([x.ids[i] for x,i in zip(blocks,candidates)]))
    cost=np.full((len(blocks),len(ids)),np.inf)
    for t,(x,i) in enumerate(zip(blocks,candidates)):
        assert np.isfinite(x.score[i]).all()
        cost[t,np.searchsorted(ids,x.ids[i])]=-x.score[i]
    clocks=np.repeat(np.arange(len(cap)),cap)
    matrix=cost[clocks]
    if fixed is None and not fill:
        matrix=np.column_stack((matrix,np.zeros((budget,budget))))
    if fill:
        assert matrix.shape[1]>=budget
    row,col=linear_sum_assignment(matrix)
    assert len(row)==(budget if fixed is None else len(fixed))
    keep=col<len(ids)
    by=[[] for _ in blocks]
    for i,j in zip(row[keep],col[keep]):
        by[clocks[i]].append(int(ids[j]))
    if fixed is not None:
        assert set(v for z in by for v in z)==set(fixed)
    if fill:
        assert [len(a) for a in by]==list(cap)
    best=-float(matrix[row,col].sum())
    assert np.isfinite(best) and best>=0.
    return best,by


def study(blocks,delay):
    greedy=pick(blocks)
    online=pick(blocks,delay)
    g=total(blocks,greedy)
    a=total(blocks,online)
    cap=[x.cap for x in blocks]
    use=list(map(len,greedy))
    fixed=[int(v) for x,p in zip(blocks,greedy) for v in x.ids[p]]
    t,_=bound(blocks,cap,fixed)
    f,selection=bound(blocks,cap)
    tf=bound(blocks,use,fixed,True)[0] if use!=cap else t
    # Even if G filled its quota, F can prefer leaving a scarce early slot empty.
    ff=bound(blocks,use,None,True)[0] if list(map(len,selection))!=use else f
    eps=max(1.,f)*1.e-11
    assert g.sum()<=tf+eps and tf<=ff+eps and tf<=t+eps
    assert max(t,ff,a.sum())<=f+eps
    return dict(cap=sum(cap),used=sum(use),deferred=sum(map(len,online)),
                filled=sum(map(len,selection)),under=int(use!=cap),
                g=float(g.sum()),t=t,f=f,tf=tf,ff=ff,online=float(a.sum()),
                early=float((a-g)[:-1].sum()),last=float(a[-1]-g[-1]))


CUTS=(.5,.8,1.,1.25,2.,4.)
SHAPE=(17,7)


def features(x,raw):
    age=x.age[raw]
    assert (age>=8).all() and (age<=128).all()
    if 0<x.cap<=len(raw):
        floor=x.score[raw[x.cap-1]]
        b=np.searchsorted(CUTS,x.score[raw]/floor,side='right')
    else:
        b=np.full(len(raw),len(CUTS),dtype=np.int64)
    return age//8,b


def labels(x,y):
    """x and y are adjacent recorded pre-pick sets, including greedy exclusions.
    If a winner waits, its substitute at x cannot compete at y. If a nonwinner
    waits, remove that same opening from y competitors. A reset on that lane
    represents a different opening and must stay in the competition.
    """
    assert np.array_equal(x.ids%4096,y.ids%4096)
    raw=ordered(x.score,x.legal)
    target=np.zeros(len(raw))
    eligible=(x.ids[raw]==y.ids[raw]) & (y.age[raw]<=128)
    if not y.cap or not len(raw):
        return raw,target
    assert np.array_equal(y.age[raw[eligible]],x.age[raw[eligible]]+8)
    win=min(x.cap,len(raw))
    winner=np.arange(len(raw))<win
    assert not (y.legal[raw]&eligible&winner).any()
    assert (y.legal[raw]|~eligible|winner).all()
    remove=x.ids[raw].copy()
    remove[:win]=x.ids[raw[win]] if win<len(raw) else -1
    q=ordered(y.score,y.legal)
    k=y.cap
    cutoff=y.score[q[k-1]] if len(q)>=k else 0.
    reserve=y.score[q[k]] if len(q)>k else 0.
    threshold=np.where(np.isin(remove,y.ids[q[:k]]),reserve,cutoff)
    target[eligible]=np.maximum(0.,y.score[raw[eligible]]-threshold[eligible])
    assert np.isfinite(target).all()
    return raw,target


class Learner:
    def __init__(self):
        self.count=np.zeros(SHAPE,np.int64)
        self.mass=np.zeros(SHAPE)
        self.positive=np.zeros(SHAPE,np.int64)

    def add(self,x,y):
        raw,target=labels(x,y)
        bins=features(x,raw)
        np.add.at(self.count,bins,1)
        np.add.at(self.mass,bins,target)
        np.add.at(self.positive,bins,target>0.)

    def estimate(self):
        by_score=self.mass.sum(0)/np.maximum(1,self.count.sum(0))
        answer=(self.mass+64.*by_score)/(self.count+64.)
        assert np.isfinite(answer).all() and (answer>=0.).all()
        return answer
