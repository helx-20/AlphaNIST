"""One uniformly sampled pre-action frame per completed path, with its terminal weight."""
from dataclasses import dataclass
import torch

CAP=350
N=4096
META=('index','root','slot','length','sample_age','class','twelfths','task')
# Classes match StableEqual20. Safety overrides assembly and timeout.


@dataclass(frozen=True)
class Cohort:
    at:int
    duration:int
    reserve:int

    @property
    def stop(self):
        return self.at-CAP

    @property
    def start(self):
        return self.stop-self.duration

    @property
    def check(self):
        return self.stop-self.reserve


def schedule(updates):
    if updates==36:
        return [Cohort(t,128,32) for t in (512,1024)]
    assert updates==5000
    return [Cohort(32*t,32*500,32*50) for t in (1000,3000)]


class Reservoir:
    def __init__(self,n,device,seed):
        self.n=n
        self.rng=torch.Generator(device=device).manual_seed(seed+4150000)
        self.x=torch.zeros((n,294),device=device)
        self.pick=torch.full((n,),-1,dtype=torch.long,device=device)
        self.identity=self.pick.clone()
        self.batch=[]
        self.parts=[]

    def copy(self,src,dst):
        # The overwritten lane is discarded, including its previous reservoir.
        for x in (self.x,self.pick,self.identity):
            x[dst]=x[src]

    def observe(self,feature,age,roots,draw=None):
        assert feature.shape==self.x.shape and feature.dtype==torch.float32
        if draw is None:
            draw=torch.rand((self.n,),device=feature.device,generator=self.rng)
        keep=draw*(age.float()+1)<1.
        self.x.copy_(torch.where(keep[:,None],feature,self.x))
        self.pick.copy_(torch.where(keep,age.long(),self.pick))
        self.identity.copy_(torch.where(keep,roots,self.identity))

    def close(self,tick,cohort,roots,age,slot,task,weight,done,failure,unsafe):
        born=roots//self.n
        ids=torch.where(done&(born>=cohort.start)&(born<cohort.stop))[0]
        index=(tick-1)*self.n+ids
        label=torch.where(unsafe,1,2*failure.long())
        units=(weight*12).round().long()
        torch._assert_async(((self.identity[ids]==roots[ids])&
                             (age[ids]+born[ids]==tick-1)&
                             ((weight[ids]*12-units[ids]).abs()<1e-5)&
                             (~unsafe[ids]|failure[ids])).all(),'invalid sampled lineage')
        z=torch.stack((index,roots[ids],slot[ids],age[ids]+1,self.pick[ids],label[ids],
                       units[ids],task[ids]),1)
        self.batch.append((self.x[ids],z.int()))
        if len(self.batch)==256 or tick==cohort.at:
            self.parts.append(tuple(torch.cat(v).cpu() for v in zip(*self.batch)))
            self.batch.clear()

    def collect(self,cohort):
        assert not self.batch and self.parts
        x,meta=[torch.cat(v) for v in zip(*self.parts)]
        self.parts.clear()
        data=dict(x=x,meta=meta,fields=META,at=cohort.at)
        validate(data,cohort,self.n)
        return data


def validate(data,cohort,n=N):
    x,m=data['x'],data['meta']
    assert data['at']==cohort.at and tuple(data['fields'])==META
    assert x.dtype==torch.float32 and x.shape==(len(m),294)
    assert all(bool(torch.isfinite(b).all()) for b in x.split(32768))
    assert m.dtype==torch.int32 and m.shape==(len(x),len(META))
    idx,root,slot,length,age,label,units,task=m.long().T
    assert (idx[1:]>idx[:-1]).all() and (idx>=0).all() and idx.max()<cohort.at*n
    born=root//n
    assert (born>=cohort.start).all() and (born<cohort.stop).all()
    assert (idx//n+1==born+length).all() and ((length>=1)&(length<=CAP)).all()
    assert ((age>=0)&(age<length)).all()
    assert ((slot>=0)&(slot<8192)&(task>=0)&(task<5)).all()
    assert ((label>=0)&(label<=2)).all() and (length[label==2]==CAP).all()
    assert torch.isin(units,torch.tensor([3,6,12,16])).all()
    order=root.argsort()
    same=root[order][1:]==root[order][:-1]
    for col in (slot,task):
        assert (col[order].diff()[same]==0).all()
    roots,inv=root.unique(return_inverse=True)
    # Each completed retained root has total weight 1 or 4/3.
    mass=torch.zeros_like(roots).index_add_(0,inv,units)
    assert ((mass==12)|(mass==16)).all()
    return born>=cohort.check
