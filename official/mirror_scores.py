"""Center each pair, then allocate the squared difference by inner products with the whole path."""
import torch
from mirror_order import triple
from stream_order import FULL,FIRST,ROOM
from stream_scores import Scores,totals

PAIRS=((0,1),(0,2),(1,2))
BANDS=('prefix','first8','next24','later')


def durations(t):
    assert (t>0).all()
    return torch.stack((torch.zeros_like(t),t.clamp_max(8),(t-8).clamp(0,24),(t-32).clamp_min(0)),-1)


def split_rows(t,when,live,prefix):
    p=t+torch.arange(32,device=when.device)
    j=p[None,:]-when[live,None]
    bands=torch.stack((j<0,(j>=0)&(j<8),(j>=8)&(j<32),j>=32),1)&prefix[live,None,:]
    assert torch.equal(bands.sum(1).bool(),prefix[live]) and not (bands.sum(1)>1).any()
    i,b=torch.where(bands.any(2))
    return live[i],bands[i,b],4*live[i]+b


def measure(Y,T,weight,centers,scale):
    """Y is the unweighted sum by segment. The weight appears once, squared, in each cost."""
    assert Y.shape[:3]==(len(weight),3,4) and T.shape==Y.shape[:2] and len(weight)>0
    left,right=centers
    dt=durations(T)
    assert torch.equal(dt.sum(2),T)
    s2=scale.double().square()
    values=[]
    parts=[]
    for u,v in PAIRS:
        delta=Y[:,u].double()-Y[:,v].double()
        d=(dt[:,u]-dt[:,v]).double()
        total=delta.sum(1)
        time=d.sum(1)
        result=totals(total,time,weight,centers,scale)/4.
        a=total-time[:,None]*left
        b=total-time[:,None]*right
        pieces=[]
        for k in range(4):
            x=delta[:,k]
            seconds=d[:,k,None]
            p=(x-seconds*left)*b+(x-seconds*right)*a
            f=torch.stack((p.sum(1),(p*s2).sum(1)),1)*weight[:,None].double().square()/8.
            pieces.append(f.cpu())
        parts.append(torch.stack(pieces,1))
        torch.testing.assert_close(parts[-1].sum(1),result,rtol=1.e-10,atol=1.e-7)
        values.append(result)
    return torch.stack(values,1),torch.stack(parts,1)


class MirrorScores(Scores):
    def admit(self,pick,w):
        ids=triple(pick)
        n=len(ids)
        assert pick.tick>=FIRST and len(self.weights)+n<=ROOM//2
        assert w.shape==(2*n,) and torch.equal(w[::2],w[1::2])
        a=pick.ages[::2].repeat_interleave(3)
        self.when=torch.cat((self.when,a.new_full(a.shape,pick.tick)))
        self.age=torch.cat((self.age,a))
        self.lanes=torch.cat((self.lanes,ids.flatten()))
        self.length=torch.cat((self.length,torch.zeros_like(a)))
        self.running=torch.cat((self.running,a.new_ones(a.shape,dtype=torch.bool)))
        self.weights=torch.cat((self.weights,w[::2]))
        assert len(self.lanes)==len(self.weights)*3 and 4*len(self.lanes)<FULL

    def active_rows(self,t,live,prefix):
        rows,support,keys=split_rows(t,self.when,live,prefix)
        return self.lanes[rows],support,keys.tolist()

    def result(self):
        assert self.full_backward and not self.running.any()
        assert ((self.length>0)&(self.length+self.age<=350)).all()
        n=len(self.weights)
        dt=self.length.view(n,3)
        z=torch.zeros(self.scale.numel(),dtype=torch.float32)
        include=durations(dt)>0
        include[:,:,0]=(self.when.view(n,3)%32>0)&(self.age.view(n,3)>0)
        need=set(torch.where(include.cpu().flatten())[0].tolist())
        assert set(self.carry)==need
        gains=[]
        parts=[]
        for i in range(0,n,3):
            j=min(i+3,n)
            y=torch.stack([self.carry.pop(k,z) for k in range(i*12,j*12)])
            y=y.reshape(j-i,3,4,-1).to(dt.device)
            g,p=measure(y,dt[i:j],self.weights[i:j],self.centers,self.scale)
            gains.append(g)
            parts.append(p)
            del y
        assert not self.carry
        # The shared reference path uses its original full rows.
        ref={k:torch.cat([r[k] for r in self.baseline]) if self.baseline else torch.empty(0,dtype=v)
             for k,v in [('birth',torch.long),('lane',torch.long),('slot',torch.long),
                         ('steps',torch.long),('weight',torch.float32),('values',torch.double)]}
        ref['values']=ref['values'].reshape(-1,2)
        gain=torch.cat(gains) if n else torch.empty(0,3,2,dtype=torch.double)
        self.bands=torch.cat(parts) if n else torch.empty(0,3,4,2,dtype=torch.double)
        return ref,dt.cpu(),gain

    def breakdown(self):
        return dict(bands=self.bands)
