"""Check Jacobian contractions, score signs, partial segments and antedating of a common prefix."""
import torch
from torch import nn
from hermite_deriv import projections,path_vjp,coefficients
from hermite_poly import decode,evaluate,components


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(6,19,bias=False)
        self.hidden=nn.Sequential(nn.LayerNorm(19),nn.Linear(19,19),nn.SiLU(),nn.Linear(19,19))
        self.output=nn.Linear(19,8)
        self.distribution=nn.Module()
        self.distribution.std_param=nn.Parameter(torch.rand(8)+.1)
        self.activation_checkpointing=False

    def forward(self,x):
        h=self.input(x['features'])
        return self.output(h+self.hidden(h))


def check():
    n,t=5,7
    net=Toy().double().eval()
    z=torch.randn(n,t,6,dtype=torch.double)
    obs=dict(features=z)
    params=list(net.parameters())
    p=sum(a.numel() for a in params)
    direction=torch.randn(n,p,dtype=z.dtype)
    loc=net(obs).detach()
    s=net.distribution.std_param
    sigma=s.detach().expand_as(loc)
    action=loc+sigma*torch.randn_like(loc)
    sigma_flat=sigma.flatten(0,1)
    eps=((action-loc)/sigma).flatten(0,1)
    q,u,v=projections(net,dict(features=z.flatten(0,1)),sigma_flat,direction)
    beta=torch.randn(n*t,45,dtype=z.dtype)
    adv=torch.randn(n,t,dtype=z.dtype)
    mask=torch.rand(n,t)>.1
    after=torch.arange(t)[None,:]>=torch.arange(n)[:,None]
    dm,ds=coefficients(action,loc,sigma,adv,mask,beta=beta,after=after)
    raw,cv=path_vjp(net,obs,dm,ds)
    base,=path_vjp(net,obs,*coefficients(action,loc,sigma,adv,mask),base_only=True)
    torch.testing.assert_close(raw,base)
    a,b,m=decode(beta)
    h=evaluate(a,b,m,eps).view(n,t)
    _,proj=components(beta,q,sigma_flat.square().reciprocal(),eps,u,v)
    torch.testing.assert_close((proj.view(n,t)*mask*after).sum(1),(direction*cv).sum(1))
    def grad(value):
        gs=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(w)).flatten() for g,w in zip(gs,params)])
    for i in range(n):
        mu=net(dict(features=z[i]))
        loss=-torch.distributions.Normal(mu,s).log_prob(action[i]).sum(1)
        torch.testing.assert_close(grad((loss*adv[i]*mask[i]).sum()),raw[i])
        ix=slice(i*t,(i+1)*t)
        out=loss*h[i]+((mu*b[ix]+s*m[ix].diagonal(dim1=1,dim2=2))/sigma[i]).sum(1)
        torch.testing.assert_close(grad((out*mask[i]*after[i]).sum()),cv[i])
        for j in range(t):
            jac=torch.stack([grad(yy)/sd for yy,sd in zip(mu[j],sigma[i,j])])
            torch.testing.assert_close(jac@jac.T,q[i*t+j])
            torch.testing.assert_close(jac@direction[i],u[i*t+j])
    assert not net.input._forward_hooks
    bad=sigma_flat.clone()
    bad[0,2]*=.9
    try:
        projections(net,dict(features=z.flatten(0,1)),bad,direction)
    except RuntimeError:
        pass
    else:
        raise AssertionError('accepted a changed scale')


if __name__=='__main__':
    torch.manual_seed(1521)
    torch.set_num_threads(1)
    check()
    print('HERMITE_DERIV_OK')
