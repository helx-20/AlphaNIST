"""Whole-trajectory cross products. Innovations are post-fork, affected scores may precede it."""
import torch
from control_batch import unpack
from control_cross import grams
from control_rows import contributions
from future_trace import innovations,recede,by_hand
from stream_scores import accumulate
from stream_order import FULL


@torch.no_grad()
def predict(actor,net,beta,packet,live,post,audit):
    assert live.shape==post.shape and not (post&~live).any()
    z=packet[post]
    b=torch.zeros_like(live,dtype=torch.float32)
    shock=torch.zeros_like(b,dtype=torch.double)
    energy=torch.zeros_like(shock)
    checks=[]
    b0,h=beta
    parts=[]
    for chunk in z.split(FULL):
        if not len(chunk):
            continue
        n=len(chunk)
        padded=torch.cat((chunk,chunk[:1].expand(FULL-n,-1)))
        args,x,_=unpack(net,padded)
        if audit and not checks:
            _,_,checks=contributions(actor,*args,probe=[0])
        eps=innovations(*args[1:])[:n]
        hval=x[:n]@h
        parts.append(torch.stack((x[:n]@b0,(eps*hval).sum(1),hval.square().sum(1)),1))
    if parts:
        y=torch.cat(parts,0)
        b[post]=y[:,0].float()
        shock[post]=y[:,1]
        energy[post]=y[:,2]
    # The copied inputs and actions on the common prefix match but the shock after
    # the split can differ. A score before the split may therefore need correction.
    c=recede(shock,live)
    if audit:
        torch.testing.assert_close(c,by_hand(shock,live),rtol=1.e-10,atol=1.e-10)
    torch._assert_async((b.isfinite()&shock.isfinite()&c.isfinite()).all(),'nonfinite correction')
    diag=torch.stack((post.sum(1),energy.sum(1),shock.square().sum(1)),1)
    return b,c.float(),diag.cpu(),checks


class HeldTape:
    def __init__(self,net,beta,centers,scale,audit):
        self.net,self.beta,self.centers,self.scale,self.audit=net,beta,centers,scale,audit
        self.current={}
        self.past={}
        self.diag={}
        self.rows=[]
        self.pairs=[]
        self.checks=[]

    def add(self,actor,st,lane,keys,packet,live,post,probe):
        assert len(keys)==len(lane)==len(packet)
        if not len(keys):
            return
        b,c,z,checks=predict(actor,self.net,self.beta,packet,live,post,self.audit and not self.checks)
        self.checks.extend(checks)
        accumulate(actor,st,lane,b,keys,self.current,probe,full_backward=True)
        accumulate(actor,st,lane,c,keys,self.past,probe,full_backward=True)
        for k,line in zip(keys,z,strict=True):
            if k in self.diag:
                self.diag[k]+=line
            else:
                self.diag[k]=line.clone()

    @staticmethod
    def take(bank,ids,paired):
        if not paired:
            return torch.stack([bank.pop(k) for k in ids])
        return torch.stack([bank.pop(2*k)-bank.pop(2*k+1) for k in ids])

    def close(self,keys,y,dt,w,paired):
        assert len(keys)==len(y)
        if paired:
            rows=torch.stack([self.diag.pop(2*k)+self.diag.pop(2*k+1) for k in keys])
            assert torch.equal(rows[:,0],dt.sum(1).cpu())
            w=w/2.
            dt=dt[:,0]-dt[:,1]
        else:
            rows=torch.stack([self.diag.pop(k) for k in keys])
            assert torch.equal(rows[:,0],dt.cpu())
        a=self.take(self.current,keys,paired).to(y.device)
        b=self.take(self.past,keys,paired).to(y.device)
        gram=grams(y,a,b,dt,w,self.centers,self.scale)
        aux=rows[:,1:]*w.double().cpu()[:,None].square()
        (self.pairs if paired else self.rows).append((gram,aux))

    def finish(self):
        assert not self.diag and not self.current and not self.past
        def combine(parts):
            if not parts:
                return torch.empty(0,2,3,3,dtype=torch.double),torch.empty(0,2,dtype=torch.double)
            return torch.cat([q for q,_ in parts]),torch.cat([r for _,r in parts])
        rc,rd=combine(self.rows)
        pc,pd=combine(self.pairs)
        return dict(reference=rc,pairs=pc,ref_diag=rd,pair_diag=pd,checks=self.checks)
