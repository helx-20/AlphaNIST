"""Restore the true 32-step grid before forming the cumulative score for each innovation."""
import torch
from control_rows import contributions,layout
from control_batch import BLOCK,CHUNK,FIELDS,unpack
from control_fit import WIDTH
from future_trace import SegmentGram,STEPS,traces,decay,innovations
from future_fit import moments
from single_cost import precise


def proof(actor,args,d,live,norm,h):
    """Compare the longest prefix in this packet to a fresh signed backward pass."""
    k=decay(live.device)[None,:,:]*live[:,None,:]*live[:,:,None]
    pick=int((k>0).sum(2).flatten().argmax())
    group,t=divmod(pick,STEPS)
    obs,action,mean,sigma=args
    pars=layout(actor)[0]
    with torch.enable_grad():
        mu=actor(obs)
        loc=mean+(mu-mu.detach())
        loss=-torch.distributions.Normal(loc,actor.distribution.std_param).log_prob(action).sum(1)
        value=k[group,t]@loss.reshape(-1,STEPS)[group].double()
        with precise():
            g=torch.autograd.grad(value,pars)
    y=torch.cat([v.flatten() for v in g]).double()
    x=d[pick//BLOCK].double()
    den=y.norm()
    sq=den.square()
    scale=den*x.norm()
    gap=(sq-norm[group,t]).abs()
    gap2=(y@x-h[group,t]).abs()
    assert (sq>0 or gap==0) and (scale>0 or gap2==0)
    a=float(gap/sq) if sq>0 else 0.
    b=float(gap2/scale) if scale>0 else 0.
    assert max(a,b)<.001,(a,b)
    return [[a,b]]


@torch.no_grad()
def project(actor,net,examples,y,span,w,center,audit):
    b=len(y)
    assert b<=CHUNK and len(examples)==b and w.shape==span.shape==(b,)
    assert y.dtype==torch.float32 and not y.requires_grad
    g=torch.empty((CHUNK,BLOCK,sum(FIELDS)),device='cpu')
    g[:]=examples[0][:1]
    flag=torch.zeros((CHUNK,BLOCK),dtype=torch.bool)
    for i,(z,m) in enumerate(zip(examples,span.tolist(),strict=True)):
        assert z.shape==(m,sum(FIELDS)) and 0<m<=350
        off=int(z[0,-2])
        assert 0<=off<STEPS and off+m<=BLOCK
        g[i,off:off+m]=z
        flag[i,off:off+m]=True
        assert torch.equal(z[:,-3],torch.arange(m))
        assert torch.equal(z[:,-2],(off+torch.arange(m))%STEPS)
    args,x,a=unpack(net,g.flatten(0,1).to(y.device))
    direction=(y.double()-span[:,None].double()*center).float()
    d=torch.cat((direction,direction[:1].expand(CHUNK-b,-1)))
    gram=SegmentGram()
    f=flag.to(y.device)
    live=f.view(-1,STEPS)
    picks=[int(torch.where(f[0])[0][j]) for j in (0,-1)] if audit else ()
    q,r,checks=contributions(actor,*args,d,picks,gram=gram)
    n,p=traces(gram.g,live,q.view_as(live),r.view_as(live))
    extra=proof(actor,args,d,live,n,p) if audit else []
    expect=(y.double()*direction).sum(1)
    got=(a*r*f.flatten()).view(CHUNK,BLOCK).sum(1)[:b]
    bound=y.double().norm(dim=1)*direction.double().norm(dim=1)
    absolute=(got-expect).abs()
    err=torch.where(bound==0.,absolute,absolute/bound)
    assert torch.isfinite(err).all() and err.max()<.001,(expect,got,bound,err)
    eps=innovations(*args[1:])
    j=f.flatten()
    weights=w[:,None].expand(-1,BLOCK)[f[:b]]
    assert x.shape==(CHUNK*BLOCK,WIDTH)
    coeff=moments(x[j],weights,q[j],r[j],a[j],n[live],p[live],eps[j])
    return coeff,float(err.max()),checks,extra


class FitTape:
    def __init__(self,net,centers,audit):
        self.net=net
        self.center=(centers[0]+centers[1])*.5
        self.audit=audit
        self.parts={}
        self.checks=[]
        self.trace=[]
        self.records=0
        self.gap=0.
        self.data=None

    def add(self,keys,packet,mask):
        x=packet[mask].cpu()
        sub=x.split(mask.sum(1).tolist())
        assert len(keys)==len(sub)
        for key,a in zip(keys,sub,strict=True):
            self.parts.setdefault(key,[]).append(a.clone())

    def closed(self,actor,keys,y,span,w):
        assert len(y)==len(keys)
        self.records+=len(y)
        for k in range(0,len(keys),CHUNK):
            j=slice(k,k+CHUNK)
            z=[torch.cat(self.parts.pop(ix)) for ix in keys[j]]
            a,g,p,rows=project(actor,self.net,z,y[j],span[j],w[j],self.center,
                                     self.audit and not self.checks)
            self.gap=max(self.gap,g)
            self.checks.extend(p)
            self.trace.extend(rows)
            if self.data is None:
                self.data=a
            else:
                for name,value in a.items():
                    self.data[name]+=value

    def finish(self):
        assert not self.parts and self.data is not None
        assert all(torch.isfinite(v).all() for v in self.data.values())
        return dict(episodes=self.records,gap=self.gap,checks=self.checks,trace_checks=self.trace,
                    **{k:z.cpu() for k,z in self.data.items()})
