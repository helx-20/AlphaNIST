"""Rank sources by safety, then choose lottery quartets by predicted total failure."""
import numpy as np
import torch

from survival_returns import CORRECTED

PROTECTED=('protect','protectret')
RETAINED=(*CORRECTED,'protectret')
FIELDS=('safety','timeout')


class Protection:
    def __init__(self,method):
        assert method in PROTECTED
        self.method=method
        self.high=[]
        self.lows=[]
        self.draws=[]

    def score(self,probs):
        assert probs.ndim==2 and probs.shape[1]==3 and probs.dtype==torch.float32
        self.risks=probs[:,1:]
        return self.risks[:,0].double()+self.risks[:,1].double()

    def record(self,p):
        self.high.append(self.risks[p.src])
        self.lows.append(self.risks[torch.cat([p.dst[:,None],p.keep],1)])
        self.draws.append(p.drop)

    def data(self):
        return dict(method=self.method,fields=list(FIELDS),high=torch.cat(self.high).cpu(),
                    low=torch.cat(self.lows).cpu(),drops=torch.cat(self.draws).cpu())


def validate(method,rows,data,hist):
    assert method in PROTECTED and data['method']==method and data['fields']==list(FIELDS)
    assert set(data)=={'method','fields','high','low','drops'}
    assert np.isin(rows[:,7],[1,3]).all() and len(rows)>0
    repeats=rows[:,7].astype(int)
    high=data['high'].numpy()
    low=data['low'].numpy()
    drops=data['drops'].numpy()
    assert high.shape==(len(rows),2) and low.shape==(int(repeats.sum()),4,2)
    assert drops.shape==(len(low),) and drops.dtype==np.int64
    assert drops.min()>=0 and drops.max()<=3
    assert np.array_equal(np.bincount(drops,minlength=4),hist)
    for v in (low,high):
        assert v.dtype==np.float32 and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
        assert v.sum(-1,dtype=np.float64).max()<=1.000001
    assert np.array_equal(high[:,0],rows[:,6])
    assert (low[:,:,0]<=np.repeat(high[:,0],repeats)[:,None]).all()
    # Rotate the ticket drawn to its original column. Check order across all
    # quartets inside each (check, task), including draws with multiple copies.
    scores=low.sum(-1,dtype=np.float64)
    ordered=np.take_along_axis(scores,(np.arange(4)-drops[:,None])%4,axis=1)
    assert (np.diff(ordered,axis=1)>=0).all()
    checks=np.repeat(rows[:,:2],repeats,axis=0)
    same=(checks[1:]==checks[:-1]).all(1)
    assert (ordered[:-1,3][same]<=ordered[1:,0][same]).all()
    def stats(v):
        return dict(n=int(v.size//2),mean=v.reshape(-1,2).mean(0,dtype=np.float64).tolist())
    result=[]
    for task in range(5):
        a=rows[:,1]==task
        chosen=low[checks[:,1]==task]
        assert a.any() and len(chosen)==repeats[a].sum()
        result.append(dict(sources=stats(high[a]),pool=stats(chosen),drawn=stats(chosen[:,0]),
                           retained=stats(chosen[:,1:])))
    return dict(fields=list(FIELDS),by_task=result)
