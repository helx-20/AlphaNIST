"""CPU regression tests with true autograd, clipped PPO and a stateful Adam."""
import torch
import numpy as np
from turn_scale import terms,schedule,serial
from turn_chain import path
from copy import deepcopy


def test():
    torch.set_num_threads(1)
    for i in range(40):
        torch.manual_seed(i)
        mu=torch.randn(1024,8)
        sigma=torch.rand(8)+.4
        actions=mu+torch.randn_like(mu)*sigma
        old=torch.distributions.Normal(mu,sigma)
        prev=old.log_prob(actions).sum(-1)
        adv=torch.randn(len(prev))
        w=.25+torch.rand(len(adv))
        shift=0. if i<10 else .1
        sig=torch.nn.Parameter(sigma.clone())
        opt=torch.optim.Adam([sig],lr=5.0625e-5)
        opt.state[sig].update(step=torch.tensor(1680020.),exp_avg=torch.randn_like(sigma)*.0005,
                              exp_avg_sq=torch.rand_like(sigma)*.0001+.0001)
        s=opt.state[sig]
        arr=[]
        for j in range(20):
            opt.zero_grad(set_to_none=True)
            m=mu+(.07 if j>0 else 0)*torch.randn_like(mu)
            new=torch.distributions.Normal(m,sig)
            ratio=(new.log_prob(actions).sum(-1)-prev).exp()
            loss=(w*(torch.maximum(-adv*ratio,-adv*ratio.clamp(.8,1.2))
                     -.006*new.entropy().sum(-1))).mean()
            a=terms((mu,sigma.expand_as(mu)),(m,sig.expand_as(m)),actions,adv,ratio,w,.2,.006,shift)
            if not shift:
                assert a[5].abs().max()<1.e-10
            loss.backward()
            np.testing.assert_allclose(-sig.grad.numpy(),a[-1].numpy(),atol=2e-6,rtol=1.e-5)
            before=dict(parts=a,s0=sig.detach().clone(),raw=sig.grad.clone(),
                        m0=s['exp_avg'].clone(),v0=s['exp_avg_sq'].clone())
            torch.nn.utils.clip_grad_norm_([sig],.075)
            opt.step()
            before.update(post=sig.grad.clone(),s=sig.detach().clone(),
                          m=s['exp_avg'].clone(),v=s['exp_avg_sq'].clone())
            arr.append(before)
        rec=dict(steps={k:torch.stack([x[k] for x in arr]*2).tolist() for k in arr[0]},
                 rates=[5.0625e-5]*40,order=[0,1],parity=False,betas=[.9,.999],eps=1.e-8,shift=shift)
        y,diag=path(rec,rec)
        np.testing.assert_allclose(y[0,:,7,:].sum(0),sig.detach().numpy()-sigma.numpy(),atol=1.e-7)
        assert 0<diag['clip']<=1.00001
        for k in ['parts','post','m0','s','v']:
            z=deepcopy(rec)
            field=z['steps'][k][4]
            (field[0] if k=='parts' else field)[2]+=.01
            try:
                path(z,z)
            except AssertionError:
                continue
            raise AssertionError(k)
    assert len(set(serial(i) for a in ('pilot','formal') for i in schedule(a)))==26
    print('40 Adam paths, 800 substeps and 200 corrupted traces checked')


if __name__=='__main__':
    test()
