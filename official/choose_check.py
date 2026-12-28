"""Independent counts by the class known at the time of the replay draw, not the end."""
import numpy as np
from return_check import Check as Original


class Check(Original):
    def __init__(self,proof,seed,width,tasks,at,slots,less):
        super().__init__(proof,seed,width,tasks,at,slots)
        assert type(less) is bool
        self.p=np.array([4,4,1 if less else 4,7,1],dtype=np.int64)
        self.eighth=np.random.Generator(np.random.PCG64(seed+907000)).integers(
            0,2**32,size=len(at)-width,dtype=np.uint32)>>29
        assert np.array_equal(self.eighth<4,self.toss)
        self.classes=proof['classes'].numpy()
        assert self.classes.shape==(len(self.eighth),) and self.classes.dtype==np.int8
        self.times=np.zeros(len(tasks),dtype=np.int64)
        self.bad=np.zeros(len(tasks),dtype=np.int64)
        # source history (incl. no archive), from scratch/read, task, launches/steps/end categories.
        self.rate=np.zeros((6,2,5,6),dtype=np.int64)
        self.mark=np.zeros(width,dtype=np.int64)
        self.current=self.overwritten=0

    def before(self,t,ix,lane,slot,age):
        super().before(t,ix,lane,slot,age)
        if t==0:
            self.rate[0,0,:,0]=self.begun[0]
        self.rate[...,1]+=np.bincount(5*self.mark+self.tasks[slot],minlength=60).reshape(6,2,5)

    def close(self,t,edge,slot,age,bad,sf):
        n=self.n
        lane=self.at[edge]%n
        fresh=self.slots[edge]
        j=slice(edge.start-n,edge.stop-n)
        assert np.all(np.diff(lane)>0)
        old=self.times[fresh]
        failures=self.bad[fresh]
        assert ((failures>=0)&(failures<=old)).all()
        status=np.select([self.height[fresh]==0,old==0,old==1,failures==0,failures==old],
                         [-1,0,1,2,4],3)
        assert np.array_equal(status,self.classes[j])
        self.toss[j]=self.eighth[j]<np.where(status<0,4,self.p[status])
        # Recover launches, durations and mutually exclusive outcomes, even on an obsolete source.
        kind=np.zeros(n,dtype=np.int64)
        kind[bad]=np.where(sf,np.where(age[bad]<8,1,2),3)
        key=(5*self.mark[lane]+self.tasks[slot[lane]])*4+kind[lane]
        self.rate[...,2:]+=np.bincount(key,minlength=240).reshape(6,2,5,4)
        live=lane[self.active[lane]>=0]
        keep=live[self.active[live]==self.recent[slot[live]]]
        self.overwritten+=len(live)-len(keep)
        self.current+=len(keep)
        np.add.at(self.times,slot[keep],1)
        np.add.at(self.bad,slot[keep],kind[keep]>0)
        rewrite=slot[bad[sf&(self.offset[bad]==0)]]
        self.times[rewrite]=0
        self.bad[rewrite]=0
        super().close(t,edge,slot,age,bad,sf)
        incoming=(status+1)*2+(self.offset[lane]>0)
        self.mark[lane]=incoming
        if t+1<self.ticks:
            self.rate[...,0]+=np.bincount(5*incoming+self.tasks[fresh],minlength=60).reshape(6,2,5)

    def report(self):
        out=super().report()
        z=self.rate
        assert not z[0,1].any() and (z>=0).all() and (z[...,2:].sum(-1)<=z[...,0]).all()
        assert z[...,0].sum()==self.begun.sum() and z[...,1].sum()==self.n*self.ticks
        assert np.array_equal(z[0,0,:,0],self.begun[:2].sum(0))
        assert np.array_equal(z[1:,:,:,0].sum(0),self.begun[2:])
        for i,arr in enumerate((self.bucket[:2].sum(0),self.bucket[2])):
            part=z[:,i].sum(0)
            assert np.array_equal(part[:,1],arr[:,0])
            assert np.array_equal(part[:,2],arr[:,2])
            assert np.array_equal(part[:,3]+part[:,4],arr[:,3])
            assert np.array_equal(part[:,5],arr[:,4])
        assert self.bucket[2,:,1].sum()==self.current+self.overwritten
        out.update(probability8=self.p.tolist(),history=['unavailable','none','once','all_ok','mixed','all_bad'],
                   by_history=z.tolist(),outcomes=['starts','steps','success','early','later','timeout'],
                   current=self.current,overwritten=self.overwritten)
        return out
