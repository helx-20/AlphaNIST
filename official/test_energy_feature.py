"""Check energy against literal gradient vectors of individual actions."""
from types import SimpleNamespace
import torch
from balance_feature import Pool,Feature
from energy_feature import Power,noise
from test_balance_feature import Small,Obs


@torch.no_grad()
def test(device='cpu',norm=False):
    torch.manual_seed(230)
    n,t=48,4
    st=SimpleNamespace(step=t)
    d=SimpleNamespace(weights=torch.ones((t,n),device=device),cursor=t,loss=True)
    actor=Small().to(device)
    if norm:
        layer=torch.nn.LayerNorm(48,eps=2.e-4,device=device)
        layer.weight.uniform_(-.8,.8)
        layer.weight[0]=0.
        layer.bias.uniform_(-.3,.3)
        actor.model=torch.nn.Sequential(actor.model[0],layer,actor.model[1],
                                        torch.nn.LayerNorm(48,device=device),actor.model[2])
    alg=SimpleNamespace(actor=actor,storage=st,entropy_coef=.006)
    pool=Pool()
    for _ in range(4):
        d.tasks=torch.randint(0,5,(t,n),device=device)
        d.failed=torch.rand(t,n,device=device)<.01
        d.weights.uniform_(.1,1.9)
        st.observations=Obs(a=torch.randn(t,n,37,device=device))
        st.actions=torch.stack([actor(st.observations[i]) for i in range(t)])
        st.actions_log_prob=torch.empty(t,n,1,device=device)
        for i in range(t):
            actor(st.observations[i])
            st.actions_log_prob[i,:,0]=actor.get_output_log_prob(st.actions[i])
        st.distribution_params=(st.actions*.8+1,st.actions*0+1)
        for key in ('values','advantages','rewards','returns'):
            setattr(st,key,torch.randn(t,n,1,device=device))
        st.dones=d.failed.unsqueeze(-1).clone()
        pool.keep(st,d)
    pool.replay(st,d,torch.randperm(n*4)[:n].tolist())
    power=Power(actor)
    for common in (True,False):
        rng=torch.get_rng_state().clone()
        g,e,z,gap=power.read(alg,d,pool,common)
        assert torch.equal(rng,torch.get_rng_state()) and all(p.grad is None for p in actor.parameters())
        if common:
            h,q,j=Feature(actor).fixed(alg,d,pool,True)
            torch.testing.assert_close(g,h)
            torch.testing.assert_close(z,q)
            assert gap==j
        assert noise(g,e,t)['shuffle']>0
        a=(st.returns-st.values-pool.avg)/pool.sd if common else st.advantages
        w=(d.weights.double()/(pool.mass if common else d.weights.double().mean())).float()
        with torch.enable_grad():
            grad=[]
            for k in range(t):
                actor(st.observations[k])
                ll=actor.get_output_log_prob(st.actions[k])
                term=-(ll*a[k,:,0]+alg.entropy_coef*actor.output_entropy)*w[k]
                v=[]
                for item in term:
                    der=torch.autograd.grad(item,list(actor.parameters()),retain_graph=True)
                    v.append(torch.cat([r.flatten() for r in der]))
                grad.append(torch.stack(v))
        all_g=torch.stack(grad)
        torch.testing.assert_close(g,all_g.mean((0,1)),rtol=2e-5,atol=1e-6)
        torch.testing.assert_close(e,all_g.double().square().sum((0,2)).cpu(),rtol=3.e-6,atol=1.e-6)
    print(device,'direct per-action gradients, fixed subspace, original normalization and RNG passed')


if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    test(norm=True)
    if torch.cuda.is_available():
        test('cuda')
        test('cuda',True)
