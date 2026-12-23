"""Both the first frame and a reservoir frame inherit the terminal outcome and path weight."""
import torch
from refresh_samples import CAP,Cohort,Reservoir,N
from pool_catalog import SIZE


META=('index','root','slot','length','sample_age','class','weight_bits','task','lineage_units')


def schedule(n):
    if n==36:
        return [Cohort(t,128,32) for t in (512,1024)]
    assert n==5000
    return [Cohort(t,16000,1600) for t in (64000,128000)]


class Samples(Reservoir):
    def __init__(self,n,device,seed):
        super().__init__(n,device,seed)
        self.initial=torch.zeros_like(self.x)
        self.start_id=self.identity.clone()

    def copy(self,src,dst):
        super().copy(src,dst)
        self.initial[dst]=self.initial[src]
        self.start_id[dst]=self.start_id[src]

    def observe(self,feature,age,roots,draw=None):
        super().observe(feature,age,roots,draw)
        self.initial.copy_(torch.where((age==0)[:,None],feature,self.initial))
        self.start_id.copy_(torch.where(age==0,roots,self.start_id))

    def close(self,tick,c,root,age,slot,task,mass,lineage,done,failure,unsafe):
        born=root//self.n
        ids=torch.where(done&(born>=c.start)&(born<c.stop))[0]
        label=torch.where(unsafe,1,2*failure.long())
        assert mass.dtype==torch.float32
        bits=mass.contiguous().view(torch.int32)
        torch._assert_async(((self.identity[ids]==root[ids])&(self.start_id[ids]==root[ids])&
                             (age[ids]+born[ids]==tick-1)&(~unsafe[ids]|failure[ids])).all(),
                            'frame and outcome from different paths')
        row=torch.stack(((tick-1)*self.n+ids,root[ids],slot[ids],age[ids]+1,self.pick[ids],label[ids],
                         bits[ids],task[ids],(12*lineage[ids]).round().long()),1)
        self.batch.append((torch.stack((self.initial[ids],self.x[ids]),1),row.int()))
        if len(self.batch)==256 or tick==c.at:
            self.parts.append(tuple(torch.cat(z).cpu() for z in zip(*self.batch)))
            self.batch.clear()

    def collect(self,c):
        assert not self.batch and self.parts
        x,meta=[torch.cat(z) for z in zip(*self.parts)]
        self.parts.clear()
        d=dict(x=x,meta=meta,fields=META,at=c.at)
        validate(d,c,self.n)
        return d


def weights(meta):
    assert meta.dtype==torch.int32
    return meta[:,6].contiguous().view(torch.float32)


def validate(d,c,n=N):
    assert tuple(d['fields'])==META and d['at']==c.at
    x,m=d['x'],d['meta']
    assert m.ndim==2 and m.shape[1]==9 and m.dtype==torch.int32 and len(m)>0
    assert x.shape==(len(m),2,294) and x.dtype==torch.float32
    assert all(torch.isfinite(t).all() for t in x.split(8192))
    end,root,slot,length,age,label,_,task,units=m.long().T
    born=root//n
    assert (end[1:]>end[:-1]).all() and end.min()>=0 and end.max()<c.at*n
    assert (born>=c.start).all() and (born<c.stop).all()
    assert torch.equal(end//n+1,born+length)
    assert ((length>=1)&(length<=CAP)&(age>=0)&(age<length)).all()
    assert torch.equal(x[age==0,0],x[age==0,1])
    assert ((slot>=0)&(slot<SIZE)&(task>=0)&(task<5)).all()
    assert ((label>=0)&(label<=2)).all() and (length[label==2]==CAP).all()
    assert torch.isin(units,torch.tensor([3,6,12,16])).all()
    w=weights(m)
    assert ((w>0)&(w<2.8)).all()
    return born>=c.check


def check_law(d,c,cells,draw,n=N):
    held=validate(d,c,n)
    m=d['meta'].long()
    slot=m[:,2]
    assert torch.equal(cells[slot]%5,m[:,7])
    weight=draw.mass(slot.to(draw.p.device),m[:,1].to(draw.p.device),n).cpu()
    assert torch.equal(weights(d['meta']),weight*(m[:,8].float()/12))
    return dict(held=int(held.sum()),paths=len(m),roots=int(m[:,1].unique().numel()))
