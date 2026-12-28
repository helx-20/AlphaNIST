"""Actor score power per 32-row column and exact mean before PPO clipping."""
import torch
from balance_feature import Feature
from energy_select import scatter


class Power(Feature):
    @torch.no_grad()
    def row_square(self,dy,ds):
        assert len(dy)==len(self.layers)
        value=ds.square().sum(-1)
        for layer,grad in zip(self.layers,dy,strict=True):
            x=self.parts[layer][0]
            assert x.shape[0]==len(ds)==len(grad)
            value.addcmul_(x.square().sum(1)+1.,grad.square().sum(1))
        return value.double()

    def read(self,alg,draw,pool,common):
        st=alg.storage
        pars=[p for p in alg.actor.parameters() if p.requires_grad]
        assert set(pars)=={self.std,*(p for m in self.layers for p in (m.weight,m.bias))}
        assert st.step==draw.cursor==pool.t and draw.loss
        assert not self.handles and not self.parts
        self.handles=[m.register_forward_hook(self.save) for m in self.layers]
        pieces=None
        energy=torch.zeros(pool.n,device=self.dev,dtype=torch.float64)
        try:
            devices=[self.dev.index] if self.dev.type=='cuda' else []
            with torch.enable_grad(),torch.random.fork_rng(devices=devices):
                mass=pool.mass if common else draw.weights.double().mean()
                grads=[torch.zeros_like(p) for p in pars]
                for i in range(pool.t):
                    alg.actor(st.observations[i],stochastic_output=True)
                    ll=alg.actor.get_output_log_prob(st.actions[i]).flatten()
                    assert torch.equal(ll.detach(),st.actions_log_prob[i].flatten())
                    if common:
                        u=(st.returns[i].flatten()-st.values[i].flatten()-pool.avg)/pool.sd
                    else:
                        u=st.advantages[i].flatten()
                    w=(draw.weights[i].double()/mass).float()
                    loss=-(u*ll+alg.entropy_coef*alg.actor.output_entropy.flatten())*w
                    assert loss.shape==(pool.n,)
                    got=torch.autograd.grad(loss.sum(),pars+[self.parts[m][1] for m in self.layers])
                    for g,r in zip(grads,got[:len(pars)],strict=True):
                        g.add_(r,alpha=1/(pool.t*pool.n))
                    dy=got[len(pars):]
                    std=alg.actor.output_std.detach()
                    torch._assert_async((std==self.std.detach()).all(),'unexpected policy deviation')
                    eps=(st.actions[i]-alg.actor.output_mean.detach())/std
                    ds=-w[:,None]*((eps.square()-1)*u[:,None]+alg.entropy_coef)/std
                    energy.add_(self.row_square(dy,ds))
                    if common:
                        q=[self.at(m,b) for m,b in zip(self.layers,dy,strict=True)]
                        if pieces is None:
                            pieces=q+[ds]
                        else:
                            for x,y in zip(pieces,q+[ds],strict=True):
                                x.add_(y)
                    self.parts.clear()
            g=torch.cat([p.flatten() for p in grads])
            assert torch.isfinite(g).all() and torch.isfinite(energy).all()
            if common:
                z=torch.cat(pieces,1)/pool.t
                gap=self.check(pars,grads,z,pool.n)
                return g,energy.cpu(),z.cpu(),gap
            return g,energy.cpu(),None,None
        finally:
            for h in self.handles:
                h.remove()
            self.parts.clear()
            self.handles=[]


def noise(g,energy,t):
    s=float(energy.sum())
    b=float(g.double().square().sum())
    return dict(row_square=s,mean_square=b,shuffle=scatter(s,b,len(energy)*t))
