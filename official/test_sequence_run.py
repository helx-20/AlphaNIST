"""Small score vectors on a full-width synthetic episode stream. No simulation or PPO updates."""
from types import SimpleNamespace as Obj
from unittest.mock import patch
import numpy as np
import torch
import sequence_run as r
import early_rollout
from sequence_schedule import FULL,ROOM,REF,POP


class Synthetic:
    """Destinations have unrelated short prior episodes. Their old histories must be erased."""
    def __init__(self):
        self.length=torch.zeros(FULL,dtype=torch.long)
        self.slot=torch.arange(FULL)
        self.due=4+(self.slot%173)
        self.flag=torch.zeros(FULL,dtype=torch.bool)
        self.order=torch.randperm(FULL)
        self.due[self.order[REF:REF+ROOM]]=3
        self.origin=torch.ones(FULL)
        self.task=self.slot%5
        self.obs={'policy':torch.zeros((FULL,150)),'perception':torch.zeros(1,768,3).expand(FULL,-1,-1)}
        self.acc=Obj(target_training=Obj(draw=Obj(total=FULL)),sampled_slots=self.slot)
        self.unwrapped=Obj(episode_length_buf=self.length,termination_manager=Obj(get_term=self.term))
        self.alg=self
        self.env=self
        self.critic=MockCritic()
        self.gamma=.995
        self.lam=.9
        self.entropy_coef=.006
        self.rnd=False
        self.actor=Obj(is_recurrent=False)
        def fields():
            return torch.zeros(32,FULL,1)
        self.storage=Obj(observations={'x':fields()},actions=fields(),dones=fields().bool(),
                         actions_log_prob=fields(),rewards=fields(),values=fields(),returns=fields(),
                         distribution_params=[fields(),fields()],step=0,clear=self.clear)
        self.tick=0
        self.actual=torch.zeros(r.STEPS,FULL)
        self.routed={}
        self.start=self.due.clone()

    def begin(self,env,copier,i,rank):
        return self.obs,self.order,self.origin,self.task,dict(seed=1)

    def term(self,k):
        return self.flag if k==r.FLAGS[3] else torch.zeros_like(self.flag)

    def act(self,obs):
        return torch.sin(torch.arange(FULL).float()*.13+self.tick*.2)*.1

    def step(self,act):
        self.actual[self.tick]=act
        self.length+=1
        self.flag=self.length==self.due
        self.length[self.flag]=0
        self.tick+=1
        return self.obs,act,self.flag,{}

    def copy(self,s,d,obs):
        assert self.tick in (8,16,24,32,64,96,128)
        self.length[d]=self.length[s]
        self.slot[d]=self.slot[s]
        self.due[d]=self.due[s]+torch.where(d%2==0,5,2)
        for x,y in zip(s.tolist(),d.tolist()):
            assert y not in self.routed
            self.routed[y]=(x,self.tick)

    def restore(self,done):
        pass

    def process_env_step(self,obs,reward,done,extras):
        st=self.storage
        st.actions[st.step,:,0]=reward
        st.rewards[st.step,:,0]=reward
        st.dones[st.step,:,0]=done
        st.step+=1

    def compute_returns(self,obs):
        st=self.storage
        m=0.
        for i in range(31,-1,-1):
            m=st.rewards[i]+(.995*.9)*m*(~st.dones[i])
            st.returns[i]=m

    def clear(self):
        self.storage.step=0


class MockCritic:
    is_recurrent=False
    def __call__(self,obs):
        return torch.zeros(FULL)


def add(actor,st,ids,adv,tally,probe=None):
    assert probe is None
    tally[:,0]+=(st.actions[:,ids,0]*adv[:,ids]).sum(0)
    tally[:,1]+=adv[:,ids].sum(0)


def value(x):
    # Directly sum the scores of an individual trajectory, including its first terminal reward.
    y=np.zeros(2)
    for i in range(0,len(x),32):
        a=0.
        for u in x[i:i+32][::-1]:
            a=float(u)+.995*.9*a
            y+=np.array([u*a,a])
    return y


def test(age):
    torch.manual_seed(899+age)
    sim=Synthetic()
    def forecast(*args):
        return torch.ones((FULL,2),dtype=torch.double)
    pair=np.array([[.015,.018],[-.04,.008]])
    scale=np.array([2.,4.])
    with patch.object(r,'DIM',2),patch.object(early_rollout,'DIM',2),patch.object(r,'add_paths',add), \
         patch.object(early_rollout,'add_paths',add),patch.object(r,'forecast',forecast), \
         patch.object(r,'begin',sim.begin),patch('grow_source.random_stamp',lambda dev:'state'), \
         patch.object(r.dist,'get_rank',lambda:0):
        out,z=r.block(sim,sim,1,None,None,tuple(torch.tensor(pair)),(torch.tensor(scale),r.POLICY),False,age)
    assert sim.tick==r.STEPS and out['union']==len(sim.routed)
    assert out['counts']==([192,192,192] if age else [192,192])
    x=sim.actual.numpy().astype(float)
    original=set()
    overlap=0
    for t in z['panels']:
        tick=t['age']
        for k,(s,d) in enumerate(zip(t['src'].tolist(),t['dst'].tolist())):
            overlap+=int(s in original)
            original.add(s)
            assert sim.routed[d]==(s,tick)
            a=int(sim.start[s])
            b=int(sim.due[d])
            assert t['steps'][k].tolist()==[a-tick,b-tick]
            # Source is always the original path, including when reselected at a later time.
            u=value(x[:a,s])
            v=value(np.r_[x[:tick,s],x[tick:b,d]])
            g=u-v-pair*(a-b)
            expected=[g[0]@g[1]/4.,(g[0]*scale)@(g[1]*scale)/4.]
            np.testing.assert_allclose(t['gain'][k],expected,rtol=3.e-5,atol=8.e-6)
    assert overlap>0
    return out,z


if __name__=='__main__':
    from single_cost import SignedProbe
    from sequence_schedule import union_bound
    torch.set_num_threads(2)
    assert [union_bound(t) for t in (0,8,16,24)]==[336,456,456,456]
    # Force all plans to capacity, including the maximal 24 early exclusions.
    order=torch.arange(FULL)
    a=r.Admission(order,16)
    score=-order.double()
    yes=torch.ones(FULL,dtype=torch.bool)
    a.choose(16,yes,score)
    p=a.choose(32,yes,score)
    assert len(p.source)==96 and p.use[24:,2].all() and not p.use[:24,2].any()
    g=torch.Generator().manual_seed(71)
    st=Obj(actions=torch.zeros(1),values=torch.zeros(32,4096,1))
    probe=SignedProbe(st,71)
    expected=torch.zeros(17,dtype=torch.double)
    for n in (1,8,29,128,63):
        z=torch.randn(n,17)
        probe.accumulate(torch.arange(n)[:,None].expand(-1,32),torch.ones(n,32),z)
        signs=2*torch.randint(2,(n,),generator=g)-1
        expected+=(z*signs[:,None]).sum(0,dtype=torch.double)
    assert probe.n==229 and torch.equal(probe.signs.get_state(),g.get_state())
    torch.testing.assert_close(probe.total,expected,rtol=1.e-12,atol=1.e-12)
    for age in (0,8,16,24):
        test(age)
    print('Direct gradients on repeated sources, early GAE, 11 storage resets, and unequal endings OK')
