"""Exact, endpoint-masked control sums. No control from the shared prefix is counted twice."""
import torch
from control_batch import pack,unpack
from control_rows import contributions
from stream_scores import accumulate
from stream_order import FULL


@torch.no_grad()
def grams(y,one,state,steps,w,centers,scale):
    """Reference: w. Pair difference: w/2. Columns are X, unit score and state control."""
    assert y.shape==one.shape==state.shape and steps.shape==w.shape==(len(y),)
    assert centers[0].shape==centers[1].shape==scale.shape==y.shape[1:]
    out=[]
    for start in range(0,len(y),4):
        j=slice(start,start+4)
        t=steps[j,None].double()
        l=torch.stack((y[j].double()-t*centers[0],one[j].double(),state[j].double()),1)
        r=l.clone()
        r[:,0]=y[j].double()-t*centers[1]
        values=[]
        for h in range(2):
            if h:
                l.mul_(scale)
                r.mul_(scale)
            k=torch.bmm(l,r.transpose(1,2))*w[j,None,None].double().square()
            values.append(.5*(k+k.transpose(1,2)))
        out.append(torch.stack(values,1).cpu())
        del l,r
    z=torch.cat(out)
    assert z.shape==(len(y),2,3,3) and torch.isfinite(z).all()
    return z


def eligible(mask,t,when):
    assert mask.ndim==2 and mask.shape==(len(when),32) and mask.dtype==torch.bool
    # The common prefix has identical b and S. It cancels in Z_a-Z_b, but
    # its GAE response is still included in the underlying X_a-X_b.
    return mask&((torch.arange(32,device=mask.device)+t)[None,:]>=when[:,None])


@torch.no_grad()
def predict(actor,net,beta,packet,live,audit):
    z=packet[live]
    b=torch.zeros_like(live,dtype=torch.float32)
    sq=torch.zeros_like(b,dtype=torch.double)
    checks=[]
    if not len(z):
        return b,sq,checks
    parts=[]
    norms=[]
    for chunk in z.split(FULL):
        padded=torch.cat((chunk,chunk[:1].expand(FULL-len(chunk),-1)))
        args,x,_=unpack(net,padded)
        q,_,proof=contributions(actor,*args,probe=[0] if audit and not checks else [])
        checks.extend(proof)
        norms.append(q[:len(chunk)])
        parts.append((x[:len(chunk)]@beta).float())
    b[live]=torch.cat(parts)
    sq[live]=torch.cat(norms)
    assert not b.requires_grad and torch.isfinite(b).all()
    return b,sq,checks


class HeldTape:
    def __init__(self,net,beta,centers,scale,audit):
        self.net,self.beta,self.centers,self.scale,self.audit=net,beta,centers,scale,audit
        self.one={}
        self.state={}
        self.diag={}
        self.rows=[]
        self.pairs=[]
        self.checks=[]

    def add(self,actor,st,lane,keys,packet,live,probe):
        assert len(keys)==len(lane)==len(packet)
        if not len(keys):
            return
        b,sq,proof=predict(actor,self.net,self.beta,packet,live,self.audit and not self.checks)
        self.checks.extend(proof)
        accumulate(actor,st,lane,live.float(),keys,self.one,probe,full_backward=True)
        accumulate(actor,st,lane,b,keys,self.state,probe,full_backward=True)
        z=torch.stack((live.sum(1),sq.sum(1),(b.double().square()*sq).sum(1)),1).cpu()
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
        a=self.take(self.one,keys,paired).to(y.device)
        b=self.take(self.state,keys,paired).to(y.device)
        gram=grams(y,a,b,dt,w,self.centers,self.scale)
        aux=rows[:,1:]*w.double().cpu()[:,None].square()
        (self.pairs if paired else self.rows).append((gram,aux))

    def finish(self):
        assert not self.diag and not self.one and not self.state
        def combine(parts):
            if not parts:
                return torch.empty(0,2,3,3,dtype=torch.double),torch.empty(0,2,dtype=torch.double)
            return torch.cat([q for q,_ in parts]),torch.cat([r for _,r in parts])
        rc,rd=combine(self.rows)
        pc,pd=combine(self.pairs)
        return dict(reference=rc,pairs=pc,ref_diag=rd,pair_diag=pd,checks=self.checks)
