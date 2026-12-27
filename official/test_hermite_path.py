import torch
from torch import nn
from hermite_poly import evaluate,decode
from hermite_path import replay,inputs,expected_rows
from test_hermite_deriv import Toy


class Mini(Toy):
    def forward(self,obs):
        x=torch.cat((obs['policy'][:,:3],obs['perception'][:,:3]),1)
        return super().forward({'features':x})


def head(x):
    assert x.size(1)==427
    return x[:,-45:]/4.


def sample(twin):
    actor=Mini().eval()
    p=sum(v.numel() for v in actor.parameters())
    sd=actor.distribution.std_param
    risk=dict(mu=torch.zeros(294),sd=torch.ones(294))
    for i,k,b in [(0,294,12),(2,12,256),(4,256,3)]:
        risk[f'layers.{i}.weight']=torch.randn(b,k)/20
        risk[f'layers.{i}.bias']=torch.randn(b)/20
    left,right=torch.randn(2,p,dtype=torch.double)/500.
    scale=torch.randn_like(left).exp()
    spans=[43,75,17,29,85,11]
    phases=[0,0,8,8,24,24]
    common=[8,8,3,3,1,1] if twin else [0]*6
    records=[]
    gs=[]
    zs=[]
    def grad(x):
        return torch.cat([g.flatten() for g in torch.autograd.grad(x,actor.parameters(),retain_graph=True)])
    for j,(steps,phase,k) in enumerate(zip(spans,phases,common,strict=True)):
        x=torch.randn(steps,2482)
        x[:,-3]=torch.arange(steps)+(14 if twin else 0)
        x[:,-2]=(torch.arange(steps)+phase)%32
        if k and j%2==1:
            x[:k,:-1]=records[-1][:k,:-1]
        obs=dict(policy=x[:,:150].clone(),perception=x[:,150:2454].clone())
        mu=actor(obs)
        x[:,2470:2478]=sd.detach()
        x[:,2462:2470]=mu.detach()
        x[:,2454:2462]=mu.detach()+sd.detach()*torch.randn_like(mu)
        if k and j%2==1:
            x[:k,:-1]=records[-1][:k,:-1]
        records.append(x)
        a=x[:,2454:2462]
        s=x[:,2470:2478]
        m=x[:,2462:2470]
        std=(a-m)/s
        d=head(inputs(risk,obs,x[:,-4],x[:,-3],x[:,-2],m))
        loc=m+(mu-mu.detach())
        lp=-torch.distributions.Normal(loc,sd).log_prob(a).sum(1)
        gs.append(grad((lp*x[:,-1]).sum()))
        c,b,M=decode(d)
        h=evaluate(c,b,M,std)
        z=lp*h+((mu*b+sd*M.diagonal(dim1=1,dim2=2))/s).sum(1)
        zs.append(grad(z.sum()))
    g=torch.stack(gs).double()
    z=torch.stack(zs).double()
    dt=torch.tensor(spans)[:,None]
    if twin:
        g,z,dt=(v[::2]-v[1::2] for v in (g,z,dt))
    x,y=g-dt*left,g-dt*right
    w=torch.rand(len(dt))+.3
    def stat(x,y):
        a=torch.stack(((x*y).sum(1),(x*y*scale.square()).sum(1)),1)
        return a*w.double()[:,None].square()/(4. if twin else 1.)
    expected=torch.stack((stat(x,y),stat((x+y)/2,z),stat(z,z),stat((x-y)/2,(x-y)/2)),2)
    tape=dict(span=torch.tensor(spans),rows=torch.cat(records),prefix=torch.tensor(common))
    args=actor,risk,tape,w,expected[:,:,0],(left,right),scale
    got,meta=replay(*args,head=head,twin=twin,paths=4)
    torch.testing.assert_close(got,expected,rtol=6.e-5,atol=5.e-5)
    if not twin:
        raw,err,data=replay(*args,fit=True,paths=4)
        torch.testing.assert_close(raw[:,:,0],expected[:,:,0],rtol=6.e-5,atol=5.e-5)
        assert err['projection']<1.e-4 and err['replay']<1.e-4
        torch.testing.assert_close(torch.tensor(err['energy'],dtype=torch.double),stat((x+y)/2,(x+y)/2)[:,0].sum(),rtol=6.e-5,atol=5.e-5)
        state,q,e,u,v,w2=expected_rows(data)
        from hermite_poly import components
        ph,t=components(head(state),q,sd.detach().square().reciprocal().expand_as(e),e,u,v)
        assert (ph>=0).all() and len(data)==sum(spans)
        torch.testing.assert_close((t*w2).double().sum(),expected[:,0,1].sum(),rtol=5.e-5,atol=1.e-4)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(88512)
    sample(False)
    sample(True)
    print('HERMITE_PATH_OK')
