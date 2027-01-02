"""Read-only four-way decomposition on data already used by the norm sampler."""
import torch
from noise_law import direct


@torch.no_grad()
def parts(x,mu0,s0,mu,s,old,adv,ratio,z,inactive,live,clip):
    n=len(x)
    assert mu0.shape==s0.shape==mu.shape==z.shape==x.shape==(n,8)
    assert s.shape==(8,) and adv.shape==ratio.shape==inactive.shape==(n,)
    assert live.shape==(n,) and 0.<clip<1.
    baseline=direct(x,mu0,s0)
    d0=(x[:,3].double()-mu0[:,3].double()).square()
    d1=(x[:,3].double()-mu[:,3].double()).square()
    v0=s0[:,3].double().square()
    v1=s[3].double().square()
    a=-adv.double()
    u00=a*(d0/v0-1.)
    u10=a*(direct(x,mu,s0)-baseline).exp()*(d1/v0-1.)
    u01=a*(direct(x,mu0,s)-baseline).exp()*(d0/v1-1.)
    u11=(-(adv*ratio)*(z[:,3].square()-1.)).double()
    r64=(direct(x,mu,s)-baseline).exp()
    raw=a*r64*(d1/v1-1.)
    pos=(adv>0)&(ratio>1.+clip)
    neg=(adv<0)&(ratio<1.-clip)
    use=live.double()
    keep64=~(((adv>0)&(r64>1.+clip))|((adv<0)&(r64<1.-clip)))
    flip=keep64!=(~inactive)
    delta=torch.stack((u00,u10,u01,u11,-u11*pos,-u11*neg,use,pos,neg,u11.abs(),flip,(use-raw*keep64).abs()),1)
    err=torch.stack(((baseline-old.reshape(-1).double()).abs().max(),
                     ((raw-u11).abs()/(1.+raw.abs())).max(),
                     (use-torch.where(pos|neg,0.,u11)).abs().max(),
                     ((pos|neg)!=inactive).double().max()))
    return delta,err


class Counter:
    def __init__(self,params,weight):
        self.params=params
        self.weight=weight
        self.results=[]
        assert params[0].shape==params[1].shape==(len(weight),8)
        self.i=0
        self.chunks=[]
        self.error=[]

    @torch.no_grad()
    def append(self,x,mu,s,old,adv,ratio,z,inactive,live,clip,active):
        a=self.i
        self.i+=len(x)
        assert self.i<=len(self.weight)
        Sl=slice(a,self.i)
        tab,e=parts(x,self.params[0][Sl],self.params[1][Sl],mu,s,old,adv,ratio,z,inactive,live,clip)
        self.error.append(torch.cat((e,(1.-active[3:4]).double())))
        self.chunks.append((tab*self.weight[Sl,None]).sum(0))

    def close(self):
        assert self.i==len(self.weight)
        self.results.append(torch.stack(self.chunks).sum(0)/self.i)
        self.chunks=[]
        self.i=0

    def dump(self):
        assert self.i==0 and len(self.results)==20
        x=torch.stack(self.results)
        e=torch.stack(self.error).max(0).values
        assert torch.isfinite(x).all() and torch.isfinite(e).all()
        assert e[0]<1.e-4 and e[1]<.002 and e[2:].max()==0.,e
        assert torch.equal(x[:,0],x[0,0].expand((20,)))
        assert ((x[:,3:6].sum(1)-x[:,6]).abs()<1.e-10*(x[:,9]+1.)).all()
        return dict(table=x.tolist(),err=e.tolist())
