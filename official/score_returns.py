"""Average the children of each per-action split on their common prefix."""
import torch
from fork_returns import ForkReturns
from score_split import FAN


def children(p):
    """One row per source, padded with its first actual copy."""
    fan=p.fan
    start=(fan-1).cumsum(0)-(fan-1)
    j=torch.arange(1,FAN,device=fan.device)
    active=j[None,:]<fan[:,None]
    pos=start[:,None]+torch.where(active,j-1,0)
    lanes=torch.cat((p.src[:,None],p.dst[pos]),1)
    torch._assert_async(((fan>=2)&(fan<=FAN)).all(),'invalid fan')
    torch._assert_async(((fan-1).sum()==len(p.dst)),'invalid copy count')
    torch._assert_async((p.src[p.owner]==p.src.repeat_interleave(
        fan-1,output_size=len(p.dst))).all(),'wrong copy order')
    return lanes


class ScoreReturns(ForkReturns):
    def record(self,tick,p):
        local=tick%32
        assert self.alg.storage.step==local and tick==32*self.rollouts+local
        if not local or not len(p.src):
            return
        assert local not in self.edges
        idx=children(p)
        self.edges[local]=(idx,p.fan)
        self.count+=len(p.src)
        self.copies+=len(p.dst)

    def pool(self,step,advantage):
        idx,fan=self.edges[step]
        st=self.alg.storage
        src=idx[:,0]
        values=st.values[step,:,0][idx]
        torch._assert_async(((values-values[:,:1]).abs()<1.e-5).all(),'starting values differ')
        torch._assert_async((st.dones[step-1,src,0]==0).all(),'ended prefix')
        torch._assert_async((st.dones[step-1,idx[:,1:],0]==1).all(),'copy over live lane')
        # Only the recursive carry changes. Child actions keep their own returns.
        x=advantage[:,0][idx]
        active=torch.arange(FAN,device=x.device)[None,:]<fan[:,None]
        mean=torch.where(active,x,0.).sum(1)/fan
        inc=(mean-x[:,0]).abs().double().sum()
        self.change=inc if self.change is None else self.change+inc
        advantage[src,0]=mean
