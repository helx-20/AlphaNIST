"""Check per-line scores against direct autograd, and virtual GAE paths by enumeration."""
from types import SimpleNamespace
import torch
from single_cost import coefficient,oracle,score_vectors,savings,wide_paths
from torch import nn


class Toy(nn.Module):
    activation_checkpointing=False

    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(5,23),nn.Tanh(),nn.Linear(23,2))
        self.distribution=nn.Module()
        self.distribution.std_param=nn.Parameter(torch.tensor([.2,.6]))

    def forward(self,x):
        return self.body(torch.cat([x['a'],x['b']],-1))


@torch.no_grad()
def main():
    torch.manual_seed(182)
    actor=Toy()
    st=SimpleNamespace()
    st.observations={'a':torch.randn(32,28,2),'b':torch.randn(32,28,3)}
    mu=actor(st.observations)
    sd=actor.distribution.std_param.expand_as(mu)
    st.distribution_params=(mu,sd)
    st.actions=mu+sd*torch.randn_like(mu)
    w=torch.rand(28)+.1
    rho=.995*.9
    root=torch.tensor([0,0,0,0,4,7,8,10,11,12,14,15,16])
    lanes=torch.tensor([0,3,5,6,4,7,8,10,11,12,14,15,16])
    value=torch.randn(32,28)
    for t in (0,8,16,24):
        h=(torch.rand(32,28)<.13)
        if t:
            h[t-1,root]=False
            h[t-1,lanes[1:4]]=True
        a,c=coefficient(t,rho,root,lanes,w,value,h)
        for i,(s,j) in enumerate(zip(root,lanes)):
            for u in range(32):
                assert a[i,u]==(s if u<t else j)
                if u<t:
                    expected=0. if h[u:t,s].any() else float(w[s]*rho**(t-u)*value[t,j])
                else:
                    expected=0. if h[t:u,j].any() else float(w[s]*value[u,j])
                assert abs(float(c[i,u])-expected)<2.e-6
        z=score_vectors(actor,st,a,c)
        for length in (1,5,len(c)):
            padded=wide_paths(actor,st,a[:length],c[:length])
            torch.testing.assert_close(padded,z[:length],rtol=3.e-5,atol=3.e-5)
        ref=torch.stack([oracle(actor,st,r,rw) for r,rw in zip(a,c)])
        torch.testing.assert_close(z,ref,rtol=3.e-5,atol=3.e-5)
        # Scatter shared prefix coefficients before reducing. Check against a
        # dense CPU Jacobian of the virtual score contributions in the toy model.
        from single_cost import SignedProbe
        recorded=SimpleNamespace(values=value[...,None],actions=st.actions)
        audit=SignedProbe(recorded,67109)
        signs=2*torch.randint(2,(len(c),),generator=torch.Generator().manual_seed(67109))-1
        audit.accumulate(a[:5],c[:5],z[:5])
        audit.accumulate(a[5:],c[5:],z[5:])
        combined=torch.zeros_like(value)
        for j in range(len(c)):
            for step in range(32):
                combined[step,a[j,step]]+=c[j,step]*signs[j]
        torch.testing.assert_close(audit.mass,combined)
        torch.testing.assert_close(audit.total,(ref*signs[:,None]).double().sum(0),atol=3.e-5,rtol=3.e-5)
        assert audit.n==len(c)
        for k in (2,4):
            n=k+3*(k-1)
            g,d=savings(z[:n],k,1)
            v=ref[:k].double().var(0).sum()
            torch.testing.assert_close(g[0],(1.-1./k)*v,rtol=3.e-5,atol=3.e-5)
            for r in range(k-1):
                selected=ref[k+3*r:k+3*r+3].double()
                torch.testing.assert_close(d[0,r],(4./3)*selected.var(0).sum(),
                                           rtol=3.e-5,atol=3.e-5)
            g2,d2=savings(torch.cat([z[:k],z[:k],z[k:n],z[k:n]]),k,2)
            torch.testing.assert_close(g.expand(2),g2)
            torch.testing.assert_close(d.expand(2,-1),d2)
    print('single-event: positions, terminal masks, direct autograd and grouped variances ok')


if __name__=='__main__':
    main()
