"""A reused lane on a segment boundary must never inherit a stale sign."""
from types import SimpleNamespace as Bag
import torch
from opposed_noise import Coupling, state, affine


class Sim:
    def __init__(self,n):
        self.n=n
        self.actor=self

    def draw(self,t):
        # Same random-number convention as the CUDA training kernel.
        w=torch.arange(8*self.n).view(-1,8)
        self.mu=(w+t).float()*.013
        self.sd=.2+(w%7).float()*.2
        eps=torch.normal(torch.zeros_like(self.mu),torch.ones_like(self.sd))
        self.eps=eps.clone()
        action=self.mu+self.sd*eps
        self.original=action.clone()
        self.transition=Bag(actions=action,distribution_params=(self.mu,self.sd),
                            actions_log_prob=self.get_output_log_prob(action))
        return action

    def get_output_log_prob(self,a):
        return torch.distributions.Normal(self.mu,self.sd,validate_args=False).log_prob(a).sum(-1)


def check(corrupt=False):
    torch.manual_seed(1226)
    n=10
    alg=Sim(n)
    ref=Sim(n)
    z=Coupling(n,96,'cpu')
    ids=torch.arange(n)
    age=torch.zeros_like(ids)
    lineage=ids.clone()
    joins={8:[(0,1),(2,3),(4,5),(6,7)],32:[(8,1),(9,2)],64:[(4,0)]}
    ends={31:[1,2,6,7],39:[9],47:[8],55:[4,5],63:[0]}
    open_={}
    st=[]
    for t in range(96):
        if t in joins:
            s,d=torch.tensor(joins[t]).T
            lineage[d]=lineage[s]
            age[d]=age[s]
            z.bind(t,s,d)
            for a,b in joins[t]:
                assert a not in open_ and b not in open_.values()
                open_[a]=b
        r=state(torch.device('cpu'))
        expected=ref.draw(t)
        after=state(torch.device('cpu'))
        torch.set_rng_state(r)
        for src,dst in open_.items():
            expected[dst]=ref.mu[dst]-ref.sd[dst]*ref.eps[src]
        action=z.act(t,alg,alg.draw,t,lineage,age)
        assert torch.equal(torch.get_rng_state(),after)
        assert torch.equal(action,expected)
        stamp=alg.transition.actions_log_prob
        assert torch.equal(stamp,alg.get_output_log_prob(expected))
        st.append((action,stamp,alg.mu,alg.sd))
        done=torch.isin(ids,torch.tensor(ends.get(t,[]),dtype=torch.long))
        open_={a:b for a,b in open_.items() if not (done[a] or done[b])}
        z.release(t+1,done)
        assert torch.equal(z.copy,torch.isin(ids,torch.tensor(list(open_.values()),dtype=torch.long)))
        age+=1
        age[done]=0
        lineage[done]=(t+1)*n+ids[done]
        if len(st)==32:
            a,p,m,s=map(torch.stack,zip(*st,strict=True))
            if corrupt:
                p[9,1]+=.1
            z.check_storage(t+1,Bag(actions=a,actions_log_prob=p.unsqueeze(-1),distribution_params=(m,s)))
            st.clear()
    rows=z.data()['ledger']
    assert rows[31].tolist()==[0,4,2,2,1,3,1,0]
    assert rows[32].tolist()==[2,3,0,0,0,0,3,1]
    assert rows[64].tolist()==[1,1,0,0,0,0,1,0]
    assert rows[-1,6]==1 and rows[:,0].sum()==7 and rows[:,5].sum()==6


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
    try:
        check(True)
    except (RuntimeError,AssertionError) as e:
        assert 'stored policy' in str(e)
    else:
        raise AssertionError('accepted log probabilities from a different action')
    print('Antithetic draws, stale lane reuse, simultaneous terminations, reset and storage verified')
