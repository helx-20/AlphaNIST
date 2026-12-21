"""Verify the cut against installed RSL-RL returns, even with a value jump."""
from types import SimpleNamespace
import torch
from tensordict import TensorDict
from rsl_rl.storage import RolloutStorage
from rsl_rl.algorithms import PPO
from branch_bootstrap import truncate


class Critic:
    is_recurrent=False
    def __call__(self,obs):
        return obs['p']
    def get_hidden_state(self):
        return None
    def reset(self,**kwargs):
        pass


def evaluate(jump):
    n=4
    obs=TensorDict(dict(p=torch.tensor([[5.],[7.],[9.],[11.]])),batch_size=[n])
    st=RolloutStorage('rl',n,32,obs,(1,))
    st.values.fill_(2.)
    st.rewards.fill_(.25)
    st.dones.zero_()
    alg=SimpleNamespace(critic=Critic(),storage=st,gamma=.875,lam=.75,
                        normalize_advantage_per_mini_batch=False)
    dst=torch.tensor([0,2])
    st.step=0
    assert truncate(alg,obs,dst,32)==0
    assert not st.dones.any() and (st.rewards==.25).all()
    for step in (8,16,24):
        st.step=step
        assert truncate(alg,obs,dst,step)==2
        st.values[step:step+8,dst]=jump
        st.rewards[step:step+7,dst]=jump/10
    assert st.dones.sum()==6
    assert (st.dones[:,1::2]==0).all() and (st.rewards[:,1::2]==.25).all()
    PPO.compute_returns(alg,obs)
    torch.testing.assert_close(st.returns[[7,15,23]][:,dst],(.25+.875*obs['p'][dst]).expand(3,-1,-1))
    assert torch.isfinite(st.advantages).all()
    return st.returns


if __name__=='__main__':
    a=evaluate(-25.)
    b=evaluate(100.)
    torch.testing.assert_close(a[:8],b[:8])
    torch.testing.assert_close(a[:,1::2],b[:,1::2])
    assert not torch.equal(a[8,0],b[8,0])
    print('PASS')
