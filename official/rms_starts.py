"""Use complete cohorts of pre-normalization, rank-local PPO advantages."""
import numpy as np
import torch

from online_starts import OnlineStarts,SPAN,HALF,CAP
from slot_advantage import HORIZON,ready,scores


def integrate(data,rows,j,block=64):
    """Recover one sum of squared raw advantages per newly closed path."""
    updates,fields,h,n=data.shape
    assert fields==3 and h==HORIZON and data.device.type=='cpu' and data.dtype==torch.float32
    lo=(j-1)*SPAN
    hi=updates*h
    assert hi+1==ready(j) and lo%h==0
    length=rows[:,3].astype(np.int64)
    end,lane=rows[:,:2].astype(np.int64).T
    start=end-length
    assert ((lane>=0)&(lane<n)&(length>0)&(length<=CAP)&(start>=lo)&
            (start<j*SPAN)&(end<=hi)&(rows[:,4]>0)).all()
    out=np.zeros(len(rows))
    # Checking only this cohort avoids a complete rollout replay per refresh.
    # Alternating begin/end indices keep partial episodes outside the sum.
    source=data[lo//h:,0].numpy()
    for i in range(0,n,block):
        take=np.flatnonzero((lane>=i)&(lane<i+block))
        if not len(take):
            continue
        ids=take[np.argsort(lane[take],kind='stable')]
        at=(lane[ids]-i)*(hi-lo)+start[ids]-lo
        after=at+length[ids]
        assert (at[1:]>=after[:-1]).all()
        raw=source[:,:,i:i+block].transpose(2,0,1).ravel()
        values=np.empty(len(raw)+1,dtype=np.float64)
        np.square(raw,out=values[:-1],dtype=np.float64)
        values[-1]=0
        pairs=np.stack((at,after),axis=1).ravel()
        out[ids]=np.add.reduceat(values,pairs)[::2]
    assert np.isfinite(out).all() and (out>=0).all()
    return out


class RmsStarts(OnlineStarts):
    """Keep the issuing ratio until termination, including across refreshes."""
    def __init__(self,cells,seed):
        super().__init__(cells,seed)
        self.moments=np.zeros((len(cells),4))
        self.head=0
        self.last_gae=0

    def _refresh(self):
        # The end of the nominal 350-action horizon can fall inside a GAE batch.
        self._flush()
        assert self.ticks+1==len(self.tables)*SPAN+CAP
        assert self.ticks<ready(len(self.tables))

    @torch.inference_mode()
    def after_returns(self,tick,data):
        assert tick==self.ticks==self.last_gae+HORIZON and not self.sealed
        self.last_gae=tick
        j=len(self.tables)
        first=ready(j)
        assert tick<first
        if tick+1!=first:
            return
        self._flush()
        issued,closed=self.pending.pop(j-1)
        # A straddling chunk can include outcomes from either of two cohorts.
        rows=torch.cat(self.chunks[self.head:]).numpy()
        start=rows[:,0]-rows[:,3]
        eligible=(start>=(j-1)*SPAN)&(start<j*SPAN)
        assert not (eligible&(rows[:,0]>tick)).any()
        rows=rows[eligible]
        while self.head<len(self.chunks):
            r=self.chunks[self.head]
            if len(r) and int(r[-1,0])>j*SPAN:
                break
            self.head+=1
        assert len(rows)>0 and int(issued.sum())==len(rows)
        assert torch.equal(issued.cpu(),closed[:,1])
        sums=integrate(data,rows,j)
        credit=np.bincount(rows[:,2],weights=sums,minlength=len(self.cells))
        self.moments*=2.**(-SPAN/HALF)
        self.moments[:,:3]+=closed.numpy()
        self.moments[:,3]+=credit
        law=scores(self.cells,self.moments)[0]
        self._set_law(first,torch.from_numpy(law))

    def audit(self):
        assert self.last_gae==self.ticks and self.ticks<ready(len(self.tables))
        result=super().audit()
        result['proposal']='rms'
        return result
