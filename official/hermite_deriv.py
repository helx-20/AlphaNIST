"""Per-fragment Gaussian gradients, Jacobian Gram matrices and trajectory projections."""
import torch
from torch import nn
from torch.func import functional_call,vjp,vmap
from single_cost import precise
from control_rows import layout
from hermite_poly import correction


@torch.no_grad()
def coefficients(action,mean,sigma,adv,valid,*,beta=None,after=None):
    """Inputs have shapes [paths,clock,channel]. Preserve the collected Gaussian parameters."""
    assert mean.shape==action.shape==sigma.shape and adv.shape==valid.shape==mean.shape[:-1]
    assert valid.dtype==torch.bool
    e=(mean-action)/sigma
    w=(adv*valid)[:,:,None]
    raw=(w*(e/sigma),w*((1.-e.square())/sigma))
    if beta is None:
        return tuple(x[:,None] for x in raw)
    assert after.shape==valid.shape and after.dtype==torch.bool and beta.shape[0]==e.numel()//8
    cm,cs=correction(beta,-e.flatten(0,1),sigma.flatten(0,1))
    return tuple(torch.stack((g,z.reshape_as(g)*(after&valid)[:,:,None]),1)
                 for g,z in zip(raw,(cm,cs),strict=True))


@torch.no_grad()
def path_vjp(actor,obs,dm,ds,*,base_only=False):
    assert not actor.activation_checkpointing
    assert dm.ndim==4 and ds.shape==dm.shape and dm.shape[1]==(1 if base_only else 2)
    assert dm.size(-1)==8 and all(t.shape[:2]==(len(dm),dm.size(2)) for t in obs.values())
    assert not (dm.requires_grad or ds.requires_grad)
    pars={k:p.detach() for k,p in actor.named_parameters() if p.requires_grad}
    def one(x,u,v):
        def fun(p):
            y=functional_call(actor,p,(x,))
            return y,p['distribution.std_param'].expand_as(y)
        _,back=vjp(fun,pars)
        with precise():
            return tuple(back((u[i],v[i]))[0] for i in range(len(u)))
    parts=vmap(one)(obs,dm,ds)
    result=tuple(torch.cat([g[k].flatten(1) for k in pars],1) for g in parts)
    for x in result:
        torch._assert_async(torch.isfinite(x).all(),'bad VJP')
    return result


@torch.no_grad()
def projections(actor,obs,sigma,direction):
    """Each row of direction belongs to one path of 'stride' rows. No per-row parameter vectors."""
    pars,idx,total=layout(actor)
    sd=actor.distribution.std_param
    assert not actor.activation_checkpointing and sd.shape==(8,)
    assert sigma.ndim==2 and sigma.shape[1]==8 and sigma.dtype==sd.dtype
    torch._assert_async(((sigma==sd)&(sigma>0.)).all(),'unexpected Gaussian scale')
    n=len(sigma)
    m=len(direction)
    assert n%m==0 and direction.shape==(m,total) and not direction.requires_grad
    assert direction.dtype==sigma.dtype and not sigma.requires_grad
    stride=n//m
    def part(v):
        return direction[:,idx[id(v)]].reshape(m,*v.shape)
    events=[]
    seen={id(sd)}
    def hook(layer,x,y):
        assert len(x)==1 and x[0].ndim==y.ndim==2 and x[0].size(0)==n==len(y)
        for p in layer.parameters(recurse=False):
            assert p.requires_grad and id(p) not in seen
            seen.add(id(p))
        events.append((layer,x[0].detach(),y))
    handles=[v.register_forward_hook(hook) for v in actor.modules() if isinstance(v,(nn.Linear,nn.LayerNorm))]
    try:
        with torch.enable_grad():
            y=actor(obs)
    finally:
        for h in handles:
            h.remove()
    assert seen==set(idx) and y.shape==sigma.shape
    cot=torch.eye(8,dtype=y.dtype,device=y.device)[:,None,:]/sigma[None,:,:]
    with torch.enable_grad(),precise():
        adj=torch.autograd.grad(y,[row[2] for row in events],grad_outputs=cot,is_grads_batched=True)
    q=sigma.new_zeros((n,8,8))
    u=sigma.new_zeros((n,8))
    v=part(sd)[:,None,:].expand(-1,stride,-1).reshape(n,8)/sigma
    with precise():
        for (layer,x,_),a in zip(events,adj,strict=True):
            jac=a.transpose(0,1).contiguous()
            if isinstance(layer,nn.Linear):
                # d(out)/d(weight) is a row-wise outer product of an adjoint and an input.
                q.add_(torch.bmm(jac,jac.transpose(1,2))*(x.square().sum(1)+(layer.bias is not None))[:,None,None])
                vt=torch.bmm(x.view(m,stride,-1),part(layer.weight).transpose(1,2))
            else:
                assert isinstance(layer,nn.LayerNorm) and layer.normalized_shape==(x.size(1),)
                assert layer.elementwise_affine
                norms=nn.functional.layer_norm(x,layer.normalized_shape,eps=layer.eps)
                ja=jac*norms[:,None,:]
                q.add_(torch.bmm(ja,ja.transpose(1,2)))
                if layer.bias is not None:
                    q.add_(torch.bmm(jac,jac.transpose(1,2)))
                vt=part(layer.weight)[:,None,:]*norms.reshape(m,stride,-1)
            if layer.bias is not None:
                vt=vt+part(layer.bias)[:,None,:]
            u.add_(torch.bmm(jac,vt.reshape(n,-1,1)).squeeze(-1))
    for x in q,u,v:
        torch._assert_async(torch.isfinite(x).all(),'bad projected direction')
    return q,u,v
