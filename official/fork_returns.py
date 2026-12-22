"""Share continuation information only across the prefix of an observed fork."""
import torch


def children(src,fan,dst):
    """Original lane first, then its one or three copies in owner order."""
    assert src.ndim==fan.ndim==dst.ndim==1 and len(src)==len(fan)>0
    start=(fan-1).cumsum(0)-(fan-1)
    torch._assert_async(((fan==2)|(fan==4)).all(),'expected two or four children')
    torch._assert_async((fan-1).sum()==len(dst),'inconsistent number of copies')
    offset=torch.arange(3,device=fan.device)
    # Padded entries point to the first copy, but are excluded from the mean.
    pos=start[:,None]+torch.where(offset[None,:]<fan[:,None]-1,offset,0)
    return torch.cat((src[:,None],dst[pos]),1)


class ForkReturns:
    """Keep individual child targets and propagate mean GAE to each shared prefix."""
    def __init__(self,alg,period=8):
        assert period in (4,8,16)
        self.period=period
        self.alg=alg
        assert alg.storage.num_transitions_per_env==32 and not alg.critic.is_recurrent
        assert not alg.normalize_advantage_per_mini_batch
        self.edges={}
        self.rollouts=0
        self.count=0
        self.copies=0
        self.change=None

    def record(self,tick,plan):
        local=tick%32
        assert self.alg.storage.step==local and tick==32*self.rollouts+local
        if not local or not len(plan.src):
            return
        assert local%self.period==0 and local not in self.edges
        idx=children(plan.src,plan.fan,plan.dst)
        torch._assert_async((plan.src[plan.owner]==idx[:,0].repeat_interleave(
            plan.fan-1,output_size=len(plan.dst))).all(),'wrong child order')
        self.edges[local]=(idx,plan.fan)
        self.count+=len(plan.src)
        self.copies+=len(plan.dst)

    def pool(self,step,advantage):
        idx,fan=self.edges[step]
        st=self.alg.storage
        src=idx[:,0]
        values=st.values[step,:,0][idx]
        torch._assert_async(((values-values[:,:1]).abs()<1.e-5).all(),'clones have different starting values')
        torch._assert_async((st.dones[step-1,src]==0).all(),'a prefix ended before its fork')
        # Any padding indexes the first real copy. The displaced lane must
        # already have been bootstrapped and closed by branch_bootstrap.truncate.
        torch._assert_async((st.dones[step-1,idx[:,1:],0]==1).all(),'unclosed displaced prefix')
        x=advantage[:,0][idx]
        pair=(x[:,0]+x[:,1])*.5
        mean=torch.where(fan==2,pair,pair*.5+(x[:,2]+x[:,3])*.25)
        inc=(mean-x[:,0]).abs().double().sum()
        self.change=inc if self.change is None else self.change+inc
        # st.returns[step] was written before changing these continuation terms.
        advantage[src,0]=mean

    @torch.inference_mode()
    def compute(self,obs):
        alg=self.alg
        st=alg.storage
        assert st.step==st.num_transitions_per_env
        state=alg.critic.get_hidden_state()
        final=alg.critic(obs).detach()
        alg.critic.reset(hidden_state=state)
        self.estimate(final)

    @torch.inference_mode()
    def estimate(self,final):
        alg=self.alg
        st=alg.storage
        adv=0
        for t in reversed(range(st.num_transitions_per_env)):
            nxt=final if t==st.num_transitions_per_env-1 else st.values[t+1]
            alive=1.-st.dones[t].float()
            td=st.rewards[t]+alive*alg.gamma*nxt-st.values[t]
            adv=td+alive*alg.gamma*alg.lam*adv
            st.returns[t]=adv+st.values[t]
            if t in self.edges:
                self.pool(t,adv)
        st.advantages=st.returns-st.values
        st.advantages=(st.advantages-st.advantages.mean())/(st.advantages.std()+1.e-8)
        self.edges.clear()
        self.rollouts+=1

    def summary(self,updates):
        assert not self.edges and self.rollouts==updates
        return [int(self.count),int(self.copies),0. if self.change is None else float(self.change)]
