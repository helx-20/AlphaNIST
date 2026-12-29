"""Independent audit of the read before the same tick writes and the onset of each replay."""
import numpy as np
from return_check import Check as Original

BANDS=['from_start','2_7','8','9_32','33_39','40_55','56_350']
ENDINGS=['success','earlier','same','later','timeout']
LIMITS=[1,7,8,32,39,55,350]


def restored(step,wide):
    return np.where(step<9,step//2,step-np.where((step>32)&wide,24,8))


class Check(Original):
    def __init__(self,proof,seed,width,tasks,at,slots,wide):
        super().__init__(proof,seed,width,tasks,at,slots)
        assert type(wide) is bool
        self.wide=wide
        self.u=np.random.Generator(np.random.PCG64(seed+907000)).integers(
            0,2**32,size=len(at)-width,dtype=np.uint32)
        assert np.array_equal(self.toss,self.u<2**31)
        self.origin=np.zeros_like(self.height)
        self.source_age=np.zeros(width,dtype=np.int64)
        self.ages=np.zeros((7,5,2),dtype=np.int64)
        self.ends=np.zeros((7,5,5),dtype=np.int64)
        self.drawn=np.zeros((7,5,2),dtype=np.int64)

    def code(self,slot):
        assert np.array_equal(self.source_age==0,self.offset==0)
        assert np.all((self.source_age==0)|(self.source_age>=2))
        return np.searchsorted(LIMITS,self.source_age)*5+self.tasks[slot]

    def before(self,t,ix,lane,slot,age):
        super().before(t,ix,lane,slot,age)
        idx=self.code(slot)*2+(age+self.offset>=32)
        self.ages+=np.bincount(idx,minlength=70).reshape(7,5,2)

    def close(self,t,edge,slot,age,bad,sf):
        done=self.at[edge]%self.n
        j=slice(edge.start-self.n,edge.stop-self.n)
        s=self.slots[edge]
        past=self.origin[s]
        assert np.array_equal(self.height[s],restored(past,self.wide))
        self.toss[j]=self.u[j]<np.where((past>32)&self.wide,7*2**29,2**31)
        new_age=np.where((past>=2)&self.toss[j],past,0)
        if t+1<self.ticks:
            g=np.searchsorted(LIMITS,past)
            self.drawn+=np.bincount((g*5+self.tasks[s])*2+(new_age>0),minlength=70).reshape(7,5,2)
        label=np.zeros(self.n,dtype=np.int64)
        diff=age[bad]+self.offset[bad]+1-self.source_age[bad]
        label[bad]=np.where(sf,2+np.sign(diff),4)
        terminal=self.code(slot)[done]*5+label[done]
        self.ends+=np.bincount(terminal,minlength=175).reshape(7,5,5)
        ids=bad[sf&(self.offset[bad]==0)]
        assert np.all(np.diff(ids)>0)
        keep=ids[np.unique(slot[ids],return_index=True)[1]]
        slots=slot[keep]
        super().close(t,edge,slot,age,bad,sf)
        self.source_age[done]=new_age
        orig=age[keep]+1
        self.origin[slots]=orig
        # The base auditor counted 2..8 as clears. Relabel those exact writes before the next tick.
        saved=slots[(orig>=2)&(orig<=8)]
        self.closed[0,saved]-=1
        self.closed[1,saved]+=1
        self.height[slots]=restored(orig,self.wide)

    def report(self):
        r=super().report()
        assert (self.closed>=0).all() and self.closed[:2].sum()==self.back
        assert self.ages.sum()==self.n*self.ticks
        assert self.drawn.sum()==self.started and self.drawn[:,:,1].sum()==self.used
        assert not self.drawn[0,:,1].any()
        np.testing.assert_array_equal(self.ages[0].sum(1),self.bucket[:2,:,0].sum(0))
        np.testing.assert_array_equal(self.ages[1:].sum((0,2)),self.bucket[2,:,0])
        for ends,bucket in [(self.ends[0],self.bucket[:2].sum(0)),(self.ends[1:].sum(0),self.bucket[2])]:
            np.testing.assert_array_equal(ends.sum(1),bucket[:,1])
            np.testing.assert_array_equal(ends[:,0],bucket[:,2])
            np.testing.assert_array_equal(ends[:,1:4].sum(1),bucket[:,3])
            np.testing.assert_array_equal(ends[:,4],bucket[:,4])
        assert not self.ages[(6 if self.wide else 5):,:,0].any()
        assert not self.ends[0,:,1:3].any()
        remaining=self.drawn[1:,:,1]-self.ends[1:].sum(2)
        assert (remaining>=0).all() and remaining.sum()<=self.n
        r['half']=dict(lead=24 if self.wide else 8,late_eighths=7 if self.wide else 4,
                       bands=BANDS,endings=ENDINGS,drawn=self.drawn.tolist(),
                       steps=self.ages.tolist(),closed=self.ends.tolist(),open=remaining.tolist())
        return r
