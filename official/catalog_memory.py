"""Update global initial-state risk after each completed cohort. No task labels enter the fit."""
import numpy as np
import torch

from global_prior import risk,smooth

WINDOW=350
HALF=900*32
PURPOSE=('histplain','histtree','histlight','flatplain')
DIVISORS={'histplain':0,'histtree':50,'histlight':200,'flatplain':0}


def calendar(updates):
    if updates==36:
        return (512,1024)
    assert updates==5000
    return tuple(t*32 for t in (*range(100,1001,100),*range(1500,5000,500)))


def correct(batch,q,previous=None):
    """Channel zero is the cohort's current proposal, channel one its immediate predecessor."""
    assert batch.dtype==np.int64 and batch.shape==(2,2,len(q))
    assert (batch>=0).all() and np.all(batch[:,0]>=batch[:,1])
    weighted=np.zeros((2,len(q)),dtype=np.float64)
    if previous is None:
        assert not batch[1].any()
    for counts,law in zip(batch,(q,previous),strict=True):
        if law is not None:
            assert law.shape==q.shape and np.isfinite(law).all() and law.min()>=.5/len(q)
            assert abs(float(law.sum())-1.)<1.e-10
            weighted+=counts.astype(np.float64)/12./(len(q)*law)
    return np.concatenate((batch.sum(0)/12.,weighted),axis=0)


class Prior:
    """Unshrunk local evidence is branch mass, including zero for a discarded path."""
    def __init__(self,score):
        assert score.ndim==1 and np.isfinite(score).all() and 0<=score.min()<=score.max()<=1
        self.score=score.copy()
        self.seen=np.zeros((4,len(score)),dtype=np.float64)
        self.tick=0

    def advance(self,tick,batch,q,previous=None):
        assert tick-self.tick>WINDOW and (self.tick==0)==(previous is None)
        part=correct(batch,q,previous)
        decay=2.**(-(tick-self.tick)/HALF)
        self.seen*=decay
        self.seen+=part
        self.tick=tick
        score,stats=risk(self.score,*self.seen)
        details=dict(tick=tick,last_birth=tick-WINDOW,decay=decay,
                     totals=part.sum(1).tolist(),history=self.seen.sum(1).tolist(),
                     seen=int(np.count_nonzero(self.seen[0])),mean=float(score.mean()),bands=stats)
        return smooth(score),details


class Ledger:
    """Record exact twelfths. Delay each cohort by one full maximum episode duration."""
    def __init__(self,changes,size,width,device):
        assert changes and np.diff([0,*changes]).min()>WINDOW
        self.edges=torch.tensor(changes,dtype=torch.long,device=device)
        self.width=width
        self.size=size
        # action ticks advance independently of the draw stream and of prior updates
        self.counts=torch.zeros((2,2*(len(changes)+1)*size),device=device,dtype=torch.int32)

    def observe(self,root,slot,weight,done,bad):
        assert root.shape==slot.shape==weight.shape==done.shape==bad.shape==(self.width,)
        assert root.dtype==torch.long and slot.dtype==torch.long and done.dtype==bad.dtype==torch.bool
        birth=root//self.width
        release=torch.bucketize(birth+WINDOW,self.edges,right=False)
        # At a boundary, resets for the next action have already used the earlier proposal.
        version=torch.bucketize(birth,self.edges,right=False)
        lag=release-version
        amount=(weight*12).round().to(torch.int32)
        valid=(amount==3)|(amount==6)|(amount==12)|(amount==16)
        torch._assert_async((valid&(amount.float()/12==weight)&(lag>=0)&(lag<=1)&
                             (slot>=0)&(slot<self.size)&(birth>=0)&(~bad|done)).all(),'invalid lineage')
        key=(release*2+lag)*self.size+slot
        self.counts.index_add_(1,key,torch.stack((amount*done,amount*bad)))

    def at(self,j):
        assert 0<=j<len(self.edges)
        return self.counts.view(2,-1,2,self.size)[:,j].transpose(0,1).contiguous()
