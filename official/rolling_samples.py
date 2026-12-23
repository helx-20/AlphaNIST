"""Unbranched episode samples from training only. Each episode has one label and one p/q."""
import torch
from refresh_samples import Cohort,Reservoir,N,CAP

META=('index','root','slot','length','sample_age','class','ratio_bits','task','ticket')


def schedule(updates):
    if updates==128:
        return [Cohort(t,128,32) for t in (512,2560)]
    assert updates==6000
    return [Cohort(t,32*500,32*50) for t in (64000,128000)]


class Paths(Reservoir):
    """Preserve age zero plus one uniformly sampled pre-action frame over the full path."""
    def __init__(self,n,device,seed):
        super().__init__(n,device,seed)
        self.initial=torch.empty_like(self.x)
        self.first_root=self.pick.clone()

    def observe(self,feature,age,roots,draw=None):
        super().observe(feature,age,roots,draw)
        self.initial.copy_(torch.where((age==0)[:,None],feature,self.initial))
        self.first_root.copy_(torch.where(age==0,roots,self.first_root))

    def close(self,tick,cohort,roots,age,slot,task,weight,done,failure,unsafe,tickets):
        assert weight.dtype==torch.float32 and weight.shape==(self.n,)
        born=roots//self.n
        ids=torch.where(done&(born>=cohort.start)&(born<cohort.stop))[0]
        label=torch.where(unsafe,1,2*failure.long())
        torch._assert_async(((self.identity[ids]==roots[ids])&(self.first_root[ids]==roots[ids])&
                             (age[ids]+born[ids]==tick-1)&(roots[ids]%self.n==ids)&
                             (~unsafe[ids]|failure[ids])).all(),'invalid rolling trajectory')
        bits=weight.contiguous().view(torch.int32)
        z=torch.stack(((tick-1)*self.n+ids,roots[ids],slot[ids],age[ids]+1,self.pick[ids],
                       label[ids],bits[ids],task[ids],tickets[ids]),1)
        self.batch.append((torch.stack((self.initial[ids],self.x[ids]),1),z.int()))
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


def weights(meta):
    assert meta.dtype==torch.int32
    return meta[:,6].contiguous().view(torch.float32)


def validate(data,cohort,n=N):
    x,m=data['x'],data['meta']
    assert data['at']==cohort.at and tuple(data['fields'])==META
    assert x.dtype==torch.float32 and x.shape==(len(m),2,294)
    assert all(bool(torch.isfinite(b).all()) for b in x.split(8192))
    assert m.dtype==torch.int32 and m.shape==(len(x),len(META)) and len(x)
    idx,root,slot,length,age,label,bits,task,ticket=m.long().T
    assert (idx[1:]>idx[:-1]).all() and (idx>=0).all() and idx.max()<cohort.at*n
    born=root//n
    assert (born>=cohort.start).all() and (born<cohort.stop).all()
    assert (idx//n+1==born+length).all() and ((length>=1)&(length<=CAP)).all()
    assert torch.equal(idx%n,root%n) and (ticket>=0).all()
    assert len(ticket.unique())==len(root.unique())==len(root)
    assert ((age>=0)&(age<length)).all()
    assert torch.equal(x[age==0,0],x[age==0,1])
    assert ((slot>=0)&(slot<8192)&(task>=0)&(task<5)).all()
    assert ((label>=0)&(label<=2)).all() and (length[label==2]==CAP).all()
    w=weights(m)
    assert ((w>0)&(w<=2.)).all()
    return born>=cohort.check


def crosscheck(data,cohort,rows,cells,n=N):
    """Recreate every terminal in the cohort from the independent online draw ledger."""
    validate(data,cohort,n)
    assert rows.dtype==torch.int32 and rows.shape[1]==7
    born=rows[:,0]-rows[:,3]
    selection=rows[(born>=cohort.start)&(born<cohort.stop)]
    end,lane,slot,length,result,bits,ticket=selection.long().T
    assert (result>0).all() and (end<cohort.at).all()
    label=torch.where(result==3,1,2*(result==2).long())
    expected=torch.stack(((end-1)*n+lane,(end-length)*n+lane,slot,length,label,bits,cells[slot]%5,ticket),1)
    assert torch.equal(data['meta'][:,[0,1,2,3,5,6,7,8]].long(),expected)
    return len(expected)

def live_rows(draw,cohort):
    """Read the committed ledger plus its unflushed suffix without advancing the sampler."""
    assert draw.ticks==cohort.at and not draw.sealed and 0<=draw.ticks-draw.offset<draw.block
    chunks=[x for x in draw.chunks if len(x) and x[-1,0]>cohort.start]
    k=draw.ticks-draw.offset
    if k:
        pending=draw.buf[:k]
        i,j=torch.where(pending[:,:,2]>0)
        chunks.append(torch.cat((torch.stack((draw.offset+i+1,j),1).int(),pending[i,j]),1).cpu())
    rows=torch.cat(chunks)
    born=rows[:,0]-rows[:,3]
    return rows[(born>=cohort.start)&(born<cohort.stop)]
