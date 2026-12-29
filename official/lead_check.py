"""Independent NumPy account, using the unsafe step known before each actual reset."""
import numpy as np
from return_check import Check as Original

BANDS=['from_start','9_32','33_39','40_55','56_350']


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
        self.ages=np.zeros((5,5,2),dtype=np.int64)
        self.ends=np.zeros((5,5,2,2),dtype=np.int64)
        self.drawn=np.zeros((5,5,2),dtype=np.int64)

    def code(self,slot,age):
        b=np.searchsorted([0,32,39,55,350],self.source_age)
        assert np.array_equal(self.source_age==0,self.offset==0)
        assert np.all((self.source_age==0)|(self.source_age>=9))
        return (b*5+self.tasks[slot])*2+(age+self.offset>=32)

    def before(self,t,ix,lane,slot,age):
        super().before(t,ix,lane,slot,age)
        self.ages+=np.bincount(self.code(slot,age),minlength=50).reshape(5,5,2)

    def close(self,t,edge,slot,age,bad,sf):
        done=self.at[edge]%self.n
        j=slice(edge.start-self.n,edge.stop-self.n)
        s=self.slots[edge]
        past=self.origin[s]
        reported=np.where(past>32,24 if self.wide else 8,8)
        assert np.array_equal(self.height[s],np.maximum(0,past-reported))
        self.toss[j]=self.u[j]<np.where(past>32,7*2**29,2**31)
        new_age=np.where((past>8)&self.toss[j],past,0)
        if t+1<self.ticks:
            g=np.searchsorted([8,32,39,55,350],past)
            self.drawn+=np.bincount((g*5+self.tasks[s])*2+(new_age>0),minlength=50).reshape(5,5,2)
        code=self.code(slot,age)[bad]
        self.ends+=np.bincount(code*2+(~sf),minlength=100).reshape(5,5,2,2)
        ids=bad[sf&(self.offset[bad]==0)]
        # Reconstruct the first lane on each tie before the original audit changes offsets.
        assert np.all(np.diff(ids)>0)
        keep=ids[np.unique(slot[ids],return_index=True)[1]]
        slots=slot[keep]
        super().close(t,edge,slot,age,bad,sf)
        self.source_age[done]=new_age
        orig=age[keep]+1
        self.origin[slots]=orig
        self.height[slots]=np.maximum(0,orig-np.where(orig>32,24 if self.wide else 8,8))

    def report(self):
        r=super().report()
        assert self.ages.sum()==self.n*self.ticks
        assert self.drawn.sum()==self.started and self.drawn[:,:,1].sum()==self.used
        assert not self.drawn[0,:,1].any()
        np.testing.assert_array_equal(self.ages[0].sum(1),self.bucket[:2,:,0].sum(0))
        np.testing.assert_array_equal(self.ages[1:].sum((0,2)),self.bucket[2,:,0])
        np.testing.assert_array_equal(self.ends.sum((0,2)),self.bucket[:,:,3:].sum(0))
        assert not self.ages[(4 if self.wide else 3):,:,0].any()
        r['late']=dict(lead=24 if self.wide else 8,bands=BANDS,drawn=self.drawn.tolist(),
                       steps=self.ages.tolist(),fail=self.ends.tolist())
        return r
