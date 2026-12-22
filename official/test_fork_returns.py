"""Check nested prefix targets against hand values and installed PPO parity."""
from types import SimpleNamespace
import torch
from rsl_rl.algorithms import PPO
from fork_returns import ForkReturns,children


class Critic:
    is_recurrent=False
    def get_hidden_state(self):
        return 'x'
    def reset(self,hidden_state):
        assert hidden_state=='x'
    def __call__(self,x):
        return x


def learner(n=12):
    st=SimpleNamespace(num_transitions_per_env=32,step=32)
    st.values=torch.zeros(32,n,1)
    st.rewards=torch.zeros_like(st.values)
    st.dones=torch.zeros_like(st.values,dtype=torch.bool)
    st.returns=torch.zeros_like(st.values)
    return SimpleNamespace(storage=st,critic=Critic(),gamma=1.,lam=1.,
                           normalize_advantage_per_mini_batch=False)


def fork(tape,tick,src,fan,dst):
    a,b,c=map(torch.tensor,(src,fan,dst))
    owner=torch.arange(len(a)).repeat_interleave(b-1)
    tape.alg.storage.step=tick%32
    tape.record(tick,SimpleNamespace(src=a,fan=b,dst=c,owner=owner))
    tape.alg.storage.step=32
    tape.alg.storage.dones[tick%32-1,dst]=1


def nested():
    alg=learner()
    a=alg.storage
    f=ForkReturns(alg)
    fork(f,8,[0,1],[2,4],[2,3,4,5])
    fork(f,16,[2,0],[2,2],[6,7])
    fork(f,24,[8],[4],[9,10,11])
    a.rewards[31,:,0]=torch.tensor([1.,1.,2.,3.,5.,7.,6.,3.,1.,2.,3.,6.])
    a.rewards[7,2,0]=.375
    a.rewards[14,2,0]=2.
    a.dones[6,0]=True
    f.compute(torch.zeros(12,1))
    # No child reward may leak into an overwritten lane's old trajectory.
    assert a.returns[7,2,0]==.375 and a.returns[15,6,0]==0
    assert a.returns[6,0,0]==0 and a.returns[7,0,0]==4.
    assert a.returns[8,0,0]==2 and a.returns[8,2,0]==6
    assert a.returns[15,2,0]==4 and a.returns[16,2,0]==2
    assert a.returns[0,1,0]==4 and a.returns[8,1,0]==1
    assert a.returns[23,8,0]==3 and a.returns[24,8,0]==1
    assert f.summary(1)[:2]==[5,9]
    expected=(a.returns-a.returns.mean())/(a.returns.std()+1.e-8)
    torch.testing.assert_close(a.advantages,expected)
    # A rollout-boundary fork cannot modify an already released prefix.
    f.alg.storage.step=0
    f.record(32,None)
    assert not f.edges


def parity():
    torch.manual_seed(974)
    alg=learner()
    alg.gamma=.995
    alg.lam=.9
    a=alg.storage
    a.values.normal_()
    a.rewards.normal_()
    a.dones.copy_(torch.rand_like(a.values)<.2)
    last=torch.randn(12,1)
    PPO.compute_returns(alg,last)
    reference=a.returns.clone(),a.advantages.clone()
    tape=ForkReturns(alg)
    tape.compute(last)
    assert torch.equal(a.returns,reference[0]) and torch.equal(a.advantages,reference[1])
    assert tape.summary(1)==[0,0,0.]


def periods():
    from branch_bootstrap import truncate
    for interval in (4,8,16):
        for j in range(interval,32,interval):
            alg=learner()
            f=ForkReturns(alg,interval)
            st=alg.storage
            st.step=j
            assert truncate(alg,torch.ones(12,1),torch.tensor([2]),j,interval)==1
            assert st.dones[j-1,2] and st.rewards[j-1,2]==1
            fork(f,j,[0],[2],[2])
            st.rewards[j,0]=4
            st.rewards[j,2]=8
            f.compute(torch.zeros(12,1))
            assert st.returns[j-1,0]==6 and st.returns[j-1,2]==1
            assert st.returns[j,0]==4 and st.returns[j,2]==8
            assert f.summary(1)[:2]==[1,1]


def discounted():
    alg=learner()
    alg.gamma=.995
    alg.lam=.9
    st=alg.storage
    st.values.fill_(.25)
    f=ForkReturns(alg)
    fork(f,24,[0],[2],[2])
    st.rewards[24,0,0]=1.
    st.rewards[24,2,0]=0.
    st.dones[24,[0,2]]=True
    f.compute(torch.zeros(12,1))
    assert abs(st.returns[23,0,0]-.995*(.25+.9*(.5-.25)))<1.e-6
    assert st.returns[24,0,0]==1 and st.returns[24,2,0]==0
    bad=ForkReturns(alg)
    fork(bad,24,[0],[2],[2])
    st.values[24,2,0]=.5
    try:
        bad.compute(torch.zeros(12,1))
    except RuntimeError as exc:
        assert 'different starting values' in str(exc)
    else:
        raise AssertionError('accepted different fork values')
    st.values[24,2,0]=.25
    st.dones[23,2,0]=False
    try:
        bad.compute(torch.zeros(12,1))
    except RuntimeError as exc:
        assert 'unclosed displaced prefix' in str(exc)
    else:
        raise AssertionError('accepted an unclosed displacement')


if __name__=='__main__':
    torch.set_num_threads(1)
    parity()
    nested()
    discounted()
    periods()
    print('FORK_RETURNS_OK')
