"""Independent scalar derivatives with the same SimBa architecture on the CPU."""
import torch
from tensordict import TensorDict
from actor_audit import network
from shuffle_rows import tensors,flat,rows


def test():
    torch.manual_seed(723)
    n=20
    obs=TensorDict(dict(policy=torch.randn(n,150),perception=torch.randn(n,2304)),batch_size=(n,))
    actor=network(obs).train()
    pars=tensors(actor)
    assert sum(p.numel() for p in pars)==1749136
    w=torch.linspace(.34,2.06,n)
    w/=w.mean()
    with torch.no_grad():
        a=actor(obs,stochastic_output=True)
        old=actor.get_output_log_prob(a).flatten()
    for x in (old,old+torch.linspace(-.5,.5,n)):
        adv=torch.randn(n)
        g,s,gs,gs0,gap,error=rows(actor,obs,a,x,adv,w,probe=range(n))
        assert error<1.e-4,error
        actor(obs,stochastic_output=True)
        r=(actor.get_output_log_prob(a).flatten()-x).exp()
        p=w*torch.maximum(-adv*r,-adv*r.clamp(.8,1.2))
        e=-.006*w*actor.output_entropy.flatten()
        t=torch.autograd.grad(p.sum(),actor.distribution.std_param,retain_graph=True)[0]
        torch.testing.assert_close(gs0,t,atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(g,flat(torch.autograd.grad((p+e).sum(),pars)))
        assert s.shape==(n,2)
    # Entropy has a nonzero row variance if and only if weights vary.
    g,s,gs,gs0,gap,error=rows(actor,obs,a,old,torch.zeros(n),w,probe=[0,19])
    assert not gap.item() and s[:,0].std()>0. and s[:,1].max()<1.e-15
    assert gs0.abs().max()<1.e-7


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    print('SHUFFLE_ROWS_OK')
