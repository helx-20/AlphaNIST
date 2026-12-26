"""Same-episode and same-segment propagation of future action innovations."""
import torch

RHO=.995*.9
STEPS=32


class SegmentGram:
    """One 32 x 32 matrix per padded segment of one episode. No cross-segment products."""
    def product(self,x):
        assert x.ndim==2 and len(x)%STEPS==0
        z=x.double().reshape(-1,STEPS,x.shape[1])
        return torch.bmm(z,z.transpose(1,2))

    def begin(self,ds):
        self.g=self.product(ds)

    def linear(self,x,a,bias):
        m=self.product(x)
        if bias:
            m+=1.
        self.g.addcmul_(m,self.product(a))

    def norm(self,ax,a,bias):
        self.g+=self.product(ax)
        if bias:
            self.g+=self.product(a)


def decay(device):
    step=torch.arange(STEPS,device=device)
    lag=step[:,None]-step[None,:]
    return (RHO**lag.clamp_min(0).double())*(lag>0)


def traces(gram,live,q,r):
    """Return ||L_t||² and <L_t,X>. Rows are separate episodes within a segment."""
    assert live.shape==q.shape==r.shape and live.shape[1:]==(STEPS,) and live.dtype==torch.bool
    assert gram.shape==(*q.shape,STEPS) and gram.dtype==q.dtype==r.dtype==torch.double
    torch._assert_async(torch.isclose(gram.diagonal(dim1=1,dim2=2),q,atol=1e-8,rtol=1e-8).all(),'Gram diagonal')
    k=decay(gram.device)[None,:,:]*live[:,None,:]*live[:,:,None]
    z=(torch.bmm(k,gram)*k).sum(-1)
    bound=(k*q.sqrt()[:,None,:]).sum(-1).square()
    torch._assert_async(((z>=-1e-10*(1.+bound))&(z<=bound+1e-10*(1.+bound))).all(),'trace norm')
    return z.clamp_min(0.),(k*r[:,None,:]).sum(-1)


def recede(noise,live):
    """One contiguous episode fragment per row. Never propagate across the end of the row."""
    assert noise.shape==live.shape and live.shape[1:]==(STEPS,) and live.dtype==torch.bool
    # For a clone, only shock locations at the fork and later contribute to the
    # difference. Its effective prefix is included in live, irrespective of its old lane.
    rises=live[:,0].long()+((~live[:,:-1])&live[:,1:]).sum(1)
    torch._assert_async((rises<=1).all(),'crossed a reset')
    return ((noise.double()*live)@decay(noise.device))*live


def by_hand(noise,live):
    x=torch.zeros_like(noise,dtype=torch.double)
    after=torch.zeros_like(noise[:,0],dtype=torch.double)
    for t in range(STEPS-1,-1,-1):
        x[:,t]=RHO*after*live[:,t]
        after=(noise[:,t]+x[:,t])*live[:,t]
    return x


def innovations(action,mean,sigma):
    assert action.shape==mean.shape==sigma.shape and action.shape[-1]==8
    z=(action.double()-mean.double())/sigma.double()
    torch._assert_async((torch.isfinite(z)&(sigma>0.)).all(),'noise')
    return z
