"""Check lane order, direct subtraction and small batch score Jacobians without GPU assets."""
import torch
import numpy as np
from sibling_device import layout,full,direct_check
from sibling_analysis import measure,HEAD


def test_layout():
    src=torch.tensor([1,3,6])
    dst=torch.tensor([7,2,5])
    loc,idx=layout(src,dst,8)
    assert loc.tolist()==[[1,7],[3,2],[6,5]]
    assert idx.tolist()==[0,0,1,1,0,2,2,0]
    for bad in (torch.tensor([1,2,5]),torch.tensor([8,2,5]),torch.tensor([-1,2,5]),torch.tensor([4,4,5])):
        try:
            layout(src,bad,8)
        except AssertionError:
            continue
        raise AssertionError('conflicting or invalid indices were accepted')


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mu=torch.nn.Linear(4,8)
        self.distribution=torch.nn.Module()
        self.distribution.std_param=torch.nn.Parameter(.2+torch.rand(8))

    def forward(self,obs):
        return self.mu(obs['x'])


def test_full():
    torch.manual_seed(6701)
    model=Policy()
    n=48
    info=dict(observed={'x':torch.randn(n,4)},src=torch.arange(n)*2,dst=4095-torch.arange(n)*3,
              actions=torch.randn(n,2,8),adv=torch.randn(n,2))
    x=np.zeros((n,12))
    x[:,0]=info['src'].numpy()
    x[:,1]=info['dst'].numpy()
    x[:,3]=np.linspace(.5,2.,n)
    x[:,8:12]=np.array([(i+j)%4<2 for i in range(n) for j in range(4)]).reshape(n,4)
    mu=model(info['observed'])[:,None]
    sd=model.distribution.std_param
    info['dist']=[v.detach().expand(n,2,8).clone() for v in (mu,sd)]
    out,err,gap=full(model,x,info,'cpu')
    assert out.shape==(4,3,48) and gap<1.e-5 and float(err.max())<1.e-5
    for j in range(4):
        y=-torch.distributions.Normal(mu,sd).log_prob(info['actions']).sum(-1)
        a=info['adv']
        w=torch.tensor(x[:,3]*x[:,8+j],dtype=torch.float32)
        for k,r in enumerate([a,a.flip(1),a-.5*a.flip(1)]):
            grad=torch.autograd.grad((w[:,None]*y*r/2).sum(),list(model.parameters()),retain_graph=True)
            torch.testing.assert_close(torch.cat([z.flatten() for z in grad]),out[j,k],rtol=1.e-5,atol=2.e-5)


def test_direct():
    torch.manual_seed(672)
    z=torch.randn(64,4,3,17)
    z[:,:,2]=z[:,:,0]-.5*z[:,:,1]
    y=direct_check(z)
    g=z[:,:,:2].double().reshape(16,4,4,2,-1).permute(1,2,3,0,4).reshape(4,4,32,-1)
    ref=measure((g@g.transpose(-2,-1)).numpy(),200)
    for k in HEAD:
        assert abs(y[k]['linear']-ref['arms'][k]['half']['change'])<1.e-10
        assert abs(y[k]['gap'])<1.e-6


if __name__=='__main__':
    torch.set_num_threads(2)
    test_layout()
    test_full()
    test_direct()
    print('sibling lanes, two-path backpropagation and direct versus linear check ok')
