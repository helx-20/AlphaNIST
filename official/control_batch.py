"""Accumulate a complete independent reference trajectory before computing score labels."""
import torch
from control_rows import contributions
from control_fit import WIDTH,design,equations

FIELDS=(150,2304,8,8,8,1,1,1,1)
BLOCK=512
CHUNK=8


@torch.no_grad()
def pack(st,adv,age,lane):
    n=len(lane)
    step=torch.arange(32,device=lane.device)[None,:].expand(n,32)
    ix=(step,lane[:,None])
    groups=(*[st.observations[k][ix] for k in ('policy','perception')],st.actions[ix],
            *[v[ix] for v in st.distribution_params],st.values[ix],age[ix][...,None],
            step[...,None],adv[ix][...,None])
    assert [z.shape for z in groups]==[(n,32,d) for d in FIELDS]
    y=torch.cat(groups,-1)
    assert y.dtype==torch.float32 and not y.requires_grad
    return y


def unpack(net,z):
    assert z.ndim==2 and z.shape[1]==sum(FIELDS) and not z.requires_grad
    p,c,a,m,s,v,h,t,u=z.split(FIELDS,-1)
    obs=dict(policy=p,perception=c)
    f=design(net,obs,v.flatten(),h.flatten(),t.flatten(),m)
    return (obs,a,m,s),f,u.flatten()


@torch.no_grad()
def checked_projection(actor,net,examples,y,span,w,center,audit):
    # A padded multiple of 4096 gives the same leading dimension as collection.
    b=len(y)
    assert b<=CHUNK and len(examples)==b and w.shape==span.shape==(b,)
    assert y.dtype==torch.float32 and not y.requires_grad
    g=torch.empty((CHUNK,BLOCK,sum(FIELDS)),device='cpu')
    g[:]=examples[0][:1]
    for i,(z,m) in enumerate(zip(examples,span.tolist(),strict=True)):
        assert z.shape==(m,sum(FIELDS)) and 0<m<=350
        g[i,:m]=z
        assert torch.equal(z[:,-3],torch.arange(m))
        assert torch.equal(z[:,-2],(z[0,-2]+torch.arange(m))%32)
    args,x,a=unpack(net,g.flatten(0,1).to(y.device))
    direction=(y.double()-span[:,None].double()*center).float()
    d=torch.cat((direction,direction[:1].expand(CHUNK-b,-1)))
    q,h,proof=contributions(actor,*args,d,[0,int(span[0])-1] if audit else ())
    live=torch.arange(BLOCK,device=y.device)[None,:]<span[:,None]
    q,h,a=[z.view(CHUNK,BLOCK)[:b] for z in (q,h,a)]
    # Normalise the signed contraction by its Cauchy bound, including null episodes.
    expect=(y.double()*direction).sum(1)
    got=(a*h*live).sum(1)
    bound=y.double().norm(dim=1)*direction.double().norm(dim=1)
    absolute=(got-expect).abs()
    err=torch.where(bound==0.,absolute,absolute/bound)
    assert torch.isfinite(err).all() and err.max()<.001,(expect,got,bound,err)
    coeff=equations(x.view(CHUNK,BLOCK,WIDTH)[:b][live],w[:,None].expand_as(h)[live],q[live],h[live],a[live])
    return coeff,float(err.max()),proof


class FitTape:
    def __init__(self,net,centers,audit):
        self.net=net
        self.center=(centers[0]+centers[1])*.5
        self.audit=audit
        self.parts={}
        self.checks=[]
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
            a,g,p=checked_projection(actor,self.net,z,y[j],span[j],w[j],self.center,
                                     self.audit and not self.checks)
            self.gap=max(self.gap,g)
            self.checks.extend(p)
            if self.data is None:
                self.data=a
            else:
                for name,value in a.items():
                    self.data[name]+=value

    def finish(self):
        assert not self.parts and self.data is not None
        assert all(torch.isfinite(v).all() for v in self.data.values())
        return dict(episodes=self.records,gap=self.gap,checks=self.checks,
                    **{k:z.cpu() for k,z in self.data.items()})
