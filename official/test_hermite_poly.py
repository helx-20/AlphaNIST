"""Compare analytical compensation, exact norms and loss derivatives with Gaussian quadrature."""
from itertools import product
import math
import numpy as np
import torch
from hermite_poly import components,correction,decode,evaluate,WIDTHS


def quadrature():
    n=3
    x,w=np.polynomial.hermite_e.hermegauss(5)
    idx=np.asarray(list(product(range(5),repeat=n)))
    e=torch.tensor(x[idx])
    prob=torch.tensor(w[idx].prod(1)/(2.*math.pi)**(n/2))
    for _ in range(16):
        jac=torch.randn(n,11,dtype=torch.double)
        sig=torch.randn(n,dtype=torch.double).exp()
        direction=torch.randn(11,dtype=torch.double)
        sd=torch.randn(n,dtype=torch.double)
        q=jac/sig[:,None]
        b=(q@direction)[None,:].expand(len(e),-1)
        v=(sd/sig)[None,:].expand_as(e)
        m=(q@q.T)[None].expand(len(e),-1,-1)
        d=(1./sig.square())[None].expand_as(e)
        for width in (1,4,10):
            a=torch.randn(width,dtype=torch.double)
            beta=a[None].expand(len(e),-1)
            dm,ds=correction(beta,e,sig)
            z=torch.cat((dm@jac,ds),dim=1)
            h=torch.ones(len(e),dtype=torch.double)*a[0]
            if width>=4:
                h+=e@a[1:4]
            if width==10:
                cross=torch.stack([e[:,0]*e[:,1],e[:,0]*e[:,2],e[:,1]*e[:,2]],1)
                h+=(e.square()-1.)@a[4:7]/math.sqrt(2.)+cross@a[7:]
            bare=torch.cat((-e@q,(1.-e.square())/sig),1)*h[:,None]
            torch.testing.assert_close(z,bare-prob@bare,rtol=2.e-12,atol=2.e-12)
            torch.testing.assert_close(prob@z,torch.zeros_like(z[0]),rtol=0.,atol=2.e-12)
            ph,k=components(beta,m,d,e,b,v)
            torch.testing.assert_close(ph,(prob@z.square().sum(1)).expand_as(ph),rtol=2.e-12,atol=2.e-12)
            torch.testing.assert_close(k,z@torch.cat((direction,sd)),rtol=2.e-12,atol=2.e-12)


def direct():
    from sensitivity_model import basis
    n=7
    e=torch.randn(n,8,dtype=torch.double)
    a=torch.randn(n,8,15,dtype=e.dtype)
    q=a@a.transpose(1,2)
    d=torch.rand_like(e)
    u,v=torch.randn_like(e),torch.randn_like(e)
    for w in WIDTHS:
        beta=torch.randn(n,w,dtype=e.dtype)
        h=evaluate(*decode(beta),e)
        target=beta[:,0] if w==1 else beta[:,0]+(basis(e,w-1)*beta[:,1:]).sum(1)
        torch.testing.assert_close(h,target)
        dm,ds=correction(beta,e,d.rsqrt())
        assert not dm.requires_grad and not ds.requires_grad
        def loss(z):
            ph,k=components(z,q,d,e,u,v)
            return (ph-2*k).sum()
        assert torch.autograd.gradcheck(loss,(beta.requires_grad_(),),fast_mode=True)
        try:
            correction(beta,e,d.rsqrt())
        except AssertionError:
            continue
        raise AssertionError('gradient leak')


if __name__=='__main__':
    torch.manual_seed(9510)
    torch.set_num_threads(1)
    quadrature()
    direct()
    print('HERMITE_POLY_OK')
