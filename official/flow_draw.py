"""Only future resets use new risks. Retain per-birth importance ratios across copies."""
import torch

from pool_catalog import WIDTH,score_table
from pool_draw import PoolStarts


class Evolving(PoolStarts):
    def __init__(self,cells,seed,risk):
        super().__init__(cells,seed,risk)
        self.cells=cells.cpu()
        self.at=[]
        self.order=[]
        self.tables=[self.q]
        self.draws=[self.counts.clone()]
        self.ratios=self.ratio.unsqueeze(0)
        self.buffer=self.q[:0]

    def draw(self,n):
        assert 0<=n<=WIDTH
        if len(self.buffer)<n:
            u=torch.rand(65536,device=self.q.device,dtype=torch.float64,generator=self.generator)
            self.tape.append(u)
            self.buffer=torch.cat((self.buffer,u))
        u,self.buffer=self.buffer[:n],self.buffer[n:]
        slots=torch.searchsorted(self.cdf,u,right=True)
        self.total+=n
        ones=torch.ones_like(slots)
        self.counts.index_add_(0,slots,ones)
        self.draws[-1].index_add_(0,slots,ones)
        return slots

    def change(self,tick,risk):
        assert tick==self.tick and tick>(self.at[-1] if self.at else 0)
        p,q=score_table(self.cells,risk)
        assert torch.equal(p,self.p.cpu())
        old=self.tables[-1].cpu()
        cdf=q.cumsum(0)
        assert (cdf.diff()>0).all() and abs(float(cdf[-1])-1)<1.e-10
        cdf[-1]=1.
        self.cdf=cdf.to(self.p.device)
        self.at.append(tick)
        self.order.append(self.total)
        self.tables.append(q.to(self.p.device))
        self.draws.append(torch.zeros_like(self.counts))
        new=(self.p/self.tables[-1]).float()
        assert new.max()*4/3<2.8
        self.ratios=torch.cat((self.ratios,new[None]),0)
        return .5*float((q-old).abs().sum())

    def mass(self,slots,roots,width=WIDTH):
        if not self.at:
            return self.ratio[slots]
        birth=roots//width
        version=(birth>self.at[0]).long()
        for boundary in self.at[1:]:
            version.add_(birth>boundary)
        return self.ratios[version,slots]

    def audit(self):
        result=super().audit()
        p=self.p
        q=torch.stack(self.tables)
        n=torch.stack(self.draws)
        assert torch.equal(n.sum(0),self.counts)
        assert n.sum(1).cumsum(0).tolist()==self.order+[self.total]
        mass=(n*(p/q)).sum(0)
        weighted=torch.zeros(5,device=p.device,dtype=p.dtype).scatter_add_(0,self.task,mass)
        result.update(weighted_draws=weighted.tolist(),versions=q.cpu(),per_version=n.cpu(),
                      after=list(self.at),reset_offset=list(self.order))
        result['min_w']=float((p/q).min())
        result['max_w']=float((p/q).max())
        result['reset_ess']=float(mass.sum().square()/(n*(p/q).square()).sum())
        result['expected_relative_ess']=float(n.sum()/(n.sum(1)*(p*p/q).sum(1)).sum())
        return result
