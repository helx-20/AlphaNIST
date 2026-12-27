"""No simulator needed. Check the archived actor and both metrics on a synthetic episode boundary."""
from pathlib import Path
import sys
import torch
from hermite_runtime import frozen
from hermite_path import replay
from hermite_poly import evaluate,decode


def run(jobs,work,dev):
    model,net,centers,scale=frozen(jobs,work,dev)
    n=34
    obs=dict(policy=torch.randn(n,150,device=dev)*.02,perception=torch.randn(n,2304,device=dev)*.02)
    s=model.distribution.std_param
    mu=model(obs)
    z=mu.detach()+s.detach()*torch.randn_like(mu)
    t=torch.arange(n,device=dev)
    v=torch.randn(n,device=dev)/300+.91
    a=torch.randn(n,device=dev)*.035
    x=torch.cat((obs['policy'],obs['perception'],z,mu.detach(),s.detach().expand_as(mu),v[:,None],
                 t[:,None],((t+24)%32)[:,None],a[:,None]),dim=1).detach()
    samples=dict(span=torch.tensor([n]),rows=x.cpu())
    act=-torch.distributions.Normal(mu,s).log_prob(z).sum(1)
    def grad(loss):
        return torch.cat([u.flatten() for u in torch.autograd.grad(loss,model.parameters(),retain_graph=True)]).double()
    g=grad((act*a).sum())
    # Check a non-zero, detached, quadratic control on the very same observations.
    fixed=torch.linspace(-.3,.1,45,device=dev).reshape(1,45)/50.
    c,b,m=decode(fixed.expand(n,-1))
    h=evaluate(c,b,m,(z-mu.detach())/s.detach())
    extra=((mu*b+s*m.diagonal(dim1=1,dim2=2))/s.detach()).sum(1)
    y=grad((act*h+extra).sum())
    w=torch.tensor([1.11])
    l,r=[g-n*k for k in centers]
    def stat(u,v):
        return torch.stack(((u*v).sum(),(u*v*scale.square()).sum())).cpu()*w[0].double()**2
    expected=torch.stack((stat(l,r),stat((l+r)/2,y),stat(y,y),stat((l-r)/2,(l-r)/2)),dim=1)[None]
    args=model,net,samples,w,expected[:,:,0],centers,scale
    got,info=replay(*args,head=lambda f:fixed.expand(len(f),-1),paths=2)
    torch.testing.assert_close(got,expected,rtol=.001,atol=1.e-8)
    _,proof,data=replay(*args,fit=True,paths=2)
    assert proof['projection']<.001 and len(data)==n
    print('HERMITE_REAL_OK',dev,info['replay'],proof['projection'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(1215)
    torch.set_float32_matmul_precision('highest')
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
