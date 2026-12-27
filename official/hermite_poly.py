"""Gaussian score control for a mean network and a separate direct standard deviation."""
import math
import torch

D=8
ROOT=math.sqrt(2.)
WIDTHS=(1,9,45)


def decode(beta,n=D):
    """M_ii=sqrt(2)*quadratic_i. The last columns follow ordered pairs i<j."""
    assert beta.ndim==2 and beta.shape[1] in (1,1+n,1+n+n*(n+1)//2)
    width=1+n+n*(n+1)//2
    z=torch.nn.functional.pad(beta,(0,width-beta.shape[1])) if beta.shape[1]<width else beta
    c,b,s,u=z.split((1,n,n,n*(n-1)//2),dim=1)
    i,j=torch.triu_indices(n,n,offset=1,device=z.device)
    m=torch.diag_embed(s*ROOT)
    m[:,i,j]=u
    m[:,j,i]=u
    return c.flatten(),b,m


def evaluate(c,b,m,e):
    assert b.shape==e.shape and c.shape==e.shape[:1] and m.shape==(*b.shape,b.shape[1])
    return c+(e*b).sum(1)+.5*((e*(m*e[:,None,:]).sum(2)).sum(1)-m.diagonal(dim1=1,dim2=2).sum(1))


def correction(beta,e,sigma):
    """Return detached coefficients to contract with J_mu and the direct sigma parameter."""
    assert not (beta.requires_grad or e.requires_grad or sigma.requires_grad)
    c,b,m=decode(beta,e.size(1))
    h=evaluate(c,b,m,e)[:,None]
    return (b-e*h)/sigma,((1.-e.square())*h+m.diagonal(dim1=1,dim2=2))/sigma


def phi(c,b,m,q,d):
    """Exact conditional norm squared. q=diag(1/sigma) J J' diag(1/sigma)."""
    assert q.shape==m.shape and b.shape==d.shape and c.shape==b.shape[:1]
    diag=m.diagonal(dim1=1,dim2=2)
    b2=b.square()
    row=m.square().sum(2)
    ell=c.square()+b2.sum(1)+.5*row.sum(1)
    norm=q.diagonal(dim1=1,dim2=2).sum(1)*ell
    norm=norm+((q*b[:,None,:])*b[:,:,None]).sum((1,2))
    norm=norm+2.*(q*(torch.bmm(m,m)+c[:,None,None]*m)).sum((1,2))
    return norm+((2.*ell[:,None]+8.*(b2+row+c[:,None]*diag)+5.*diag.square())*d).sum(1)


def contraction(c,b,m,e,u,v):
    """u=J_mu U/sigma, v=U_sigma/sigma with U the full centered trajectory."""
    assert u.shape==v.shape==e.shape
    h=evaluate(c,b,m,e)
    y=(-u*e+v*(1.-e.square())).sum(1)
    return y*h+(u*b+v*m.diagonal(dim1=1,dim2=2)).sum(1)


def components(beta,q,d,e,u,v):
    c,b,m=decode(beta,e.shape[1])
    return phi(c,b,m,q,d),contraction(c,b,m,e,u,v)
