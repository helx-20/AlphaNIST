"""Direct log-probability and finite two-device batch checks for sibling subtraction."""
import numpy as np
import torch
from sibling_analysis import cross,relative,measure
from sibling_residual import residual,view
from sibling_gradient import directions


def test_actions():
    torch.set_num_threads(2)
    torch.manual_seed(836)
    n=9
    mu=torch.randn(n,8,dtype=torch.double,requires_grad=True)
    sd=(.2+torch.rand(8,dtype=torch.double)).requires_grad_()
    w=torch.rand(n,dtype=torch.double)
    y=torch.randn(n,2,8,dtype=torch.double)
    adv=torch.randn(n,2,dtype=torch.double)
    use=torch.rand(n,4)>.5
    a,b=directions(adv,w,mu[:,None].expand_as(y).detach(),sd.expand_as(y).detach(),y,use)
    for j in range(4):
        for beta in [0.,.5,1.]:
            term=-torch.distributions.Normal(mu[:,None],sd).log_prob(y).sum(2)
            loss=(term*(adv-beta*adv.flip(1))*w[:,None]*use[:,j,None]/2.).sum()
            ga,gb=torch.autograd.grad(loss,(mu,sd))
            torch.testing.assert_close(ga,a[j,0]-beta*a[j,1])
            torch.testing.assert_close(gb,(b[j,0]-beta*b[j,1]).sum(0))
            q=use[:,j]
            r=view(residual(adv[q].numpy(),w[q].numpy()))
            z=adv[q]*w[q,None]
            change=((z-beta*z.flip(1))**2).sum()/(z**2).sum()-1.
            assert abs(change.item()-(beta**2-2*beta*r['weighted']))<1.e-12


def test_matrix():
    rng=np.random.default_rng(763)
    a=rng.normal(size=(4,4,2,12,41))
    x=a.reshape(4,4,24,41)
    grams=x@x.swapaxes(2,3)
    n=np.ones((2,12),int)
    n[1,:6]=2
    n[1,6:]=0
    c,u=cross(grams[0,2],n)
    for i,y in enumerate(n):
        p,q=(v.repeat(y,axis=0) for v in a[0,2])
        def calc(p,q):
            return ((p-p.mean(0))*(q-q.mean(0))).sum()/11.
        np.testing.assert_allclose(c[i],[calc(p,p),calc(q,q),calc(p,q)])
        np.testing.assert_allclose(c[i]+u[i],[(p*p).sum()/12.,(q*q).sum()/12.,(p*q).sum()/12.])
        np.testing.assert_allclose(relative(c[i]),[calc(p-b*q,p-b*q)/calc(p,p)-1 for b in [.5,1.]])
    out=measure(grams,100)
    assert out['joint']==8 and len(out['arms'])==4


if __name__=='__main__':
    test_actions()
    test_matrix()
    print('sibling Gaussian scores, paired cross terms, repeated batches and trace identities ok')
