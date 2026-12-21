"""Check terminal reward translation in the pinned PPO implementation on CPU."""
from types import SimpleNamespace
import torch
from rsl_rl.algorithms import PPO


class Identity:
    def __call__(self,x):
        return x

    def get_hidden_state(self):
        return None

    def reset(self,hidden_state):
        assert hidden_state is None


def batch(gamma,offset=0,value_shift=0,cut_shift=None,normalize=True):
    # Each column has its own episode boundaries. -1 means running,
    # 0 and 1 are actual failure and success. -2 is a replaced trajectory.
    code=torch.tensor([[-1,-1,-1],[-1,0,-1],[1,-1,-2],[-1,1,-1],[0,-1,1]])
    done=code>=0
    cut=code==-2
    v=torch.linspace(.125,.75,18,dtype=torch.float64).view(6,3,1)+value_shift
    if cut_shift is None:
        cut_shift=value_shift
    rewards=torch.where(done,code+offset,0).double()
    rewards[cut]=gamma*(.375+cut_shift)
    st=SimpleNamespace(values=v[:-1],dones=(done|cut).unsqueeze(2),rewards=rewards.unsqueeze(2),
                       num_transitions_per_env=5,returns=torch.zeros_like(v[:-1]))
    algo=SimpleNamespace(storage=st,gamma=gamma,lam=.9,critic=Identity(),
                         normalize_advantage_per_mini_batch=not normalize)
    PPO.compute_returns(algo,v[-1])
    # One logit per state. The signed gradient is checked after centering,
    # clipping and nonuniform sample weighting, at fixed old action probabilities.
    logits=torch.linspace(-1.,1.,15,dtype=torch.float64).view_as(st.values).requires_grad_()
    ratio=logits.sigmoid()/.5
    surrogate=torch.minimum(ratio*st.advantages,ratio.clamp(.8,1.2)*st.advantages)
    weights=torch.tensor([.5,1.,2.]).reshape(1,3,1)
    grad,=torch.autograd.grad(-(weights*surrogate).mean(),logits)
    return st.returns,st.advantages,grad


def test():
    for normalize in (True,False):
        r,a,g=batch(1.,normalize=normalize)
        rs,x,h=batch(1.,-1,-1,normalize=normalize)
        torch.testing.assert_close(rs,r-1,atol=1e-12,rtol=0)
        torch.testing.assert_close(x,a,atol=1e-12,rtol=0)
        torch.testing.assert_close(h,g,atol=1e-12,rtol=0)

    def reject(ref,other):
        assert (other[1]-ref[1]).abs().max()>.001
        assert (other[2]-ref[2]).abs().max()>1.e-6

    reject(batch(1.),batch(1.,-1,0))
    reject(batch(1.),batch(1.,-1,-1,cut_shift=0))
    reject(batch(.995),batch(.995,-1,-1))

    # A Bernoulli choice between immediate success and a failure at T=350.
    # This is the exact start-state objective, independent of any critic.
    theta=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
    def expected_grad(gamma,offset):
        p=theta.sigmoid()
        value=p*(1+offset)+(1-p)*gamma**349*offset
        return torch.autograd.grad(value,theta)[0]
    torch.testing.assert_close(expected_grad(1.,0),expected_grad(1.,-1))
    torch.testing.assert_close(expected_grad(.995,0)*.995**349,expected_grad(.995,-1))


if __name__=='__main__':
    test()
    print('PASS')
