"""Boundary release. Work in the actual stochastic continuation and average both coin outcomes."""
import torch
from refit_credit import RefitScores
from stream_scores import totals


def partitions(when,steps):
    """The first action after a fork counts as one step. All three cuts are at segment ends."""
    n=len(when)
    assert steps.shape==(n,2) and when.ndim==1
    assert (steps>0).all() and (steps<=350).all() and (when%8==0).all()
    offset=32-when%32
    stop=offset[:,None]+32*torch.arange(3,device=when.device)
    used=torch.minimum(steps[:,None,:],stop[:,:,None])
    tail=steps[:,None,:]-used
    assert (tail>=0).all() and torch.equal(used+tail,steps[:,None,:].expand_as(used))
    assert (used[:,1:]>=used[:,:-1]).all()
    return used,tail


class CutScores(RefitScores):
    """Keep the two-sided cumulative difference at an edge only while at least one side is live."""
    def __init__(self,order,centers,scale):
        super().__init__(order,centers,scale)
        self.edge={}
        self.rest=[]
        self.spent=[]

    def segment(self,t,actor,st,adv,age,slot,ratio,probe=None):
        super().segment(t,actor,st,adv,age,slot,ratio,probe)
        tick=self.when[::2]
        assert torch.equal(tick,self.when[1::2])
        edge=t//32-tick//32
        assert (edge>=0).all()
        keep=(edge<3)&self.running.reshape(-1,2).any(1)
        rows=torch.where(keep)[0]
        for i,k in zip(rows.tolist(),edge[rows].tolist(),strict=True):
            assert (i,k) not in self.edge
            # The prefix in the splitting segment is part of the cumulative score.
            # If one side is over its contribution stays unchanged in self.carry.
            y=self.carry[2*i]-self.carry[2*i+1]
            self.edge[i,k]=(y,self.length[2*i:2*i+2].clone())

    def audit_part(self,j,delta,dt,w):
        super().audit_part(j,delta,dt,w)
        n=len(delta)
        sl=slice(2*j,2*(j+n))
        steps=self.length[sl].view(-1,2)
        when=self.when[sl][::2]
        used,tail=partitions(when,steps)
        assert torch.equal(dt,steps[:,0]-steps[:,1])
        rest=torch.zeros((n,3,2),dtype=torch.double)
        for k in range(3):
            r=tail[:,k,:]
            ix=torch.where(r.any(1))[0]
            if len(ix):
                saved=[self.edge.pop((j+i,k)) for i in ix.tolist()]
                heads,lengths=zip(*saved,strict=True)
                assert torch.equal(torch.stack(lengths),used[ix,k])
                # Compute the signed remaining vector, not the difference of squared norms.
                y=delta[ix].double()-torch.stack(heads).to(delta.device,torch.double)
                span=r[ix,0]-r[ix,1]
                rest[ix.cpu(),k]=totals(y,span,w[ix],self.centers,self.scale)/4.
            # Missing rows (both already terminated) have exactly zero residual.
        assert torch.isfinite(rest).all()
        self.rest.append(rest)
        self.spent.append(used.cpu().to(torch.int16))

    def breakdown(self):
        out=super().breakdown()
        assert not self.edge
        n=len(self.weights)
        rest=torch.cat(self.rest) if n else torch.empty(0,3,2,dtype=torch.double)
        used=torch.cat(self.spent) if n else torch.empty(0,3,2,dtype=torch.int16)
        assert rest.shape==used.shape==(n,3,2)
        return dict(**out,residual=rest,spent=used)
