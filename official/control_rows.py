"""One negative log-likelihood score per action, never a dense per-action parameter tensor."""
import torch
from torch import nn
from single_cost import precise


def layout(actor):
    params=[v for v in actor.parameters() if v.requires_grad]
    idx={}
    stop=0
    for v in params:
        assert id(v) not in idx
        idx[id(v)]=slice(stop,stop+v.numel())
        stop+=v.numel()
    return params,idx,stop


@torch.no_grad()
def contributions(actor,obs,action,mean,sigma,direction=None,probe=(),*,gram=None):
    """Rows within each group belong to one path. The projection is optional."""
    pars,idx,p=layout(actor)
    sd=actor.distribution.std_param
    assert not actor.activation_checkpointing and sd.ndim==1
    assert action.ndim==2 and action.shape==mean.shape==sigma.shape and action.shape[1]==len(sd)
    n=len(action)
    assert n and not any(x.requires_grad for x in (action,mean,sigma))
    torch._assert_async(((sigma==sd)&(sigma>0.)).all(),'unexpected standard deviation')
    if direction is not None:
        assert direction.ndim==2 and direction.shape[1]==p and n%len(direction)==0
        assert direction.dtype==torch.float32 and not direction.requires_grad
        m=len(direction)
        stride=n//m
        def param(v):
            return direction[:,idx[id(v)]].reshape(m,*v.shape)
    e=(mean-action)/sigma
    dm=e/sigma
    ds=(1.-e.square())/sigma
    events=[]
    seen={id(sd)}
    def hook(module,args,out):
        assert len(args)==1 and args[0].ndim==out.ndim==2 and len(args[0])==len(out)==n
        for v in module.parameters(recurse=False):
            assert v.requires_grad and id(v) not in seen
            seen.add(id(v))
        events.append((module,args[0].detach(),out))
    handles=[m.register_forward_hook(hook) for m in actor.modules() if isinstance(m,(nn.Linear,nn.LayerNorm))]
    try:
        with torch.enable_grad():
            mu=actor(obs)
    finally:
        for h in handles:
            h.remove()
    assert mu.shape==mean.shape and seen==set(idx) and events
    with torch.enable_grad(),precise():
        adj=torch.autograd.grad(mu,[z[2] for z in events],dm,retain_graph=bool(probe))
    q=ds.double().square().sum(1)
    if gram is not None:
        gram.begin(ds)
    r=torch.zeros_like(q)
    checks=[]
    with precise():
        if direction is not None:
            r+=(ds.reshape(m,stride,-1).double()*param(sd)[:,None,:]).sum(2).flatten()
        for (layer,x,_),a in zip(events,adj,strict=True):
            if isinstance(layer,nn.Linear):
                if gram is not None:
                    gram.linear(x,a,layer.bias is not None)
                q+=(x.double().square().sum(1)+(layer.bias is not None))*a.double().square().sum(1)
                if direction is not None:
                    v=torch.bmm(x.reshape(m,stride,-1),param(layer.weight).transpose(1,2))
                    if layer.bias is not None:
                        v+=param(layer.bias)[:,None,:]
                    r+=(v.reshape(n,-1).double()*a).sum(1)
            else:
                assert isinstance(layer,nn.LayerNorm) and layer.elementwise_affine
                assert layer.normalized_shape==(x.shape[1],)
                u=torch.nn.functional.layer_norm(x,layer.normalized_shape,eps=layer.eps)
                ax=a.double()*u
                if gram is not None:
                    gram.norm(ax,a,layer.bias is not None)
                q+=ax.square().sum(1)
                if layer.bias is not None:
                    q+=a.double().square().sum(1)
                if direction is not None:
                    v=ax.reshape(m,stride,-1)*param(layer.weight)[:,None,:]
                    if layer.bias is not None:
                        v+=a.reshape(m,stride,-1).double()*param(layer.bias)[:,None,:]
                    r+=v.sum(2).flatten()
        for row in probe:
            assert 0<=row<n
            with torch.enable_grad():
                loc=mean[row]+(mu[row]-mu[row].detach())
                logp=torch.distributions.Normal(loc,sd).log_prob(action[row])
                # A frozen Gaussian action and an explicitly detached mean input.
                g=torch.autograd.grad(-logp.sum(),pars,retain_graph=True)
            direct=torch.cat([z.flatten() for z in g]).double()
            sq=direct@direct
            den=sq.sqrt()
            assert den>0.
            qerr=(sq-q[row]).abs()/sq
            rerr=sq.new_zeros(())
            if direction is not None:
                d=direction[row//stride].double()
                bound=den*d.norm()
                if bound==0:
                    assert r[row]==0.
                else:
                    rerr=(direct@d-r[row]).abs()/bound
            assert float(qerr)<.001 and float(rerr)<.001,(float(qerr),float(rerr))
            checks.append([float(qerr),float(rerr)])
    torch._assert_async((torch.isfinite(q)&torch.isfinite(r)&(q>=0.)).all(),'row contribution')
    return q,r,checks
