"""One allocation in a 32-step rollout. Linear score-function contributions only."""
import torch
from torch.func import functional_call,grad,vmap,vjp
from contextlib import contextmanager,nullcontext


@contextmanager
def precise():
    """Keep inference at the original setting. Only the reverse pass uses FP32 GEMMs."""
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        assert not torch.backends.cuda.matmul.allow_tf32
        yield
    finally:
        torch.set_float32_matmul_precision(old)
        assert torch.get_float32_matmul_precision()==old


def coefficient(t,rho,root,lane,origin,raw,done):
    """GAE tail entering each score term. Omit reset episodes and fixed prefix TDs."""
    assert 0<=t<len(raw) and root.shape==lane.shape and raw.shape==done.shape
    n=len(raw)
    idx=torch.arange(n,device=lane.device)
    a=torch.where(idx<t,root[:,None],lane[:,None])
    h=done[idx,a].bool()
    y=raw[idx,a]
    w=origin[root]
    if t:
        active=(~h[:,:t]).flip(1).int().cumprod(1).flip(1)
        torch._assert_async(active[:,-1].all(),'attempted to branch at a reset')
        y[:,:t]=active*(rho**(t-idx[:t]))*y[:,t:t+1]
    y[:,t+1:]*=(~h[:,t:-1]).int().cumprod(1)
    return a,w.to(y)[:,None]*y


def score_vectors(actor,storage,lanes,coefficients,*,full_backward=False):
    """VJPs of the actor, with the Gaussian score evaluated at the collected parameters."""
    params={k:v.detach() for k,v in actor.named_parameters() if v.requires_grad}
    t=torch.arange(lanes.shape[1],device=lanes.device)
    idx=(t,lanes)
    x={k:v[idx].detach() for k,v in storage.observations.items()}
    mean,sigma=[v[idx].detach() for v in storage.distribution_params]
    action=storage.actions[idx].detach()
    assert not actor.activation_checkpointing and mean.shape==sigma.shape==action.shape
    std=params['distribution.std_param']
    torch._assert_async(((sigma==std)&(sigma>0)).all(),'expected direct scalar standard deviations')
    e=(mean-action)/sigma
    dmu=coefficients[...,None]*(e/sigma)
    ds=coefficients[...,None]*((1.-e.square())/sigma)
    def directional(p,obs,dm,ds):
        mu=functional_call(actor,p,(obs,))
        return (mu*dm+p['distribution.std_param']*ds).sum()
    if full_backward:
        def one(obs,dm,s):
            value,backward=vjp(lambda p:directional(p,obs,dm,s),params)
            with precise():
                return backward(torch.ones_like(value))[0]
        g=vmap(one)(x,dmu,ds)
    else:
        g=vmap(grad(directional),in_dims=(None,0,0,0))(params,x,dmu,ds)
    return torch.cat([g[k].flatten(1) for k in params],1)


def pairs(y):
    """All unordered distances in each group of 2, 3 or 4, accumulated in float64."""
    b,k,d=y.shape
    assert b>0 and 2<=k<=4 and d>0
    return torch.stack([(y[:,i]-y[:,j]).square().sum(1,dtype=torch.double)
                        for i in range(k) for j in range(i)]).sum(0)


def savings(y,k,b):
    """Row order: k source lanes, then k−1 quartets of three observed donors."""
    assert k in (2,4) and len(y)==b*(k+3*(k-1)) and y.ndim==2
    gain=pairs(y[:b*k].reshape(b,k,-1))/(k*k)
    cost=pairs(y[b*k:].reshape(b*(k-1),3,-1)).view(b,k-1)*(2./9.)
    return gain,cost

def oracle(actor,st,lanes,coeff):
    """Independent per-episode check using direct autograd and recorded Gaussian parameters."""
    params=[p for p in actor.parameters() if p.requires_grad]
    t=torch.arange(len(lanes),device=lanes.device)
    obs={k:v[t,lanes].detach() for k,v in st.observations.items()}
    mu,sd=[v[t,lanes].detach() for v in st.distribution_params]
    a=st.actions[t,lanes].detach()
    with torch.enable_grad():
        z=actor(obs)
        m=mu+(z-z.detach())
        sigma=actor.distribution.std_param
        assert (sigma==sd).all()
        ll=torch.distributions.Normal(m,sigma).log_prob(a)
        grad1=torch.autograd.grad(-(ll.sum(-1)*coeff).sum(),params)
    return torch.cat([p.flatten() for p in grad1])


def full_oracle(actor,st,lanes,coeff):
    """Support exactly one virtual path in each batch of 4,096 real observations."""
    assert lanes.shape==coeff.shape==(32,) and st.actions.shape[:2]==(32,4096)
    pars=[p for p in actor.parameters() if p.requires_grad]
    result=torch.zeros(sum(p.numel() for p in pars),dtype=torch.float64,device=coeff.device)
    gap=coeff.new_zeros(())
    # Reproduce both the input shapes and the actor's stochastic forward call.
    with torch.enable_grad(),torch.random.fork_rng(devices=[coeff.device.index]):
        for t in range(32):
            actor(st.observations[t],stochastic_output=True)
            logp=actor.get_output_log_prob(st.actions[t]).flatten()
            gap=torch.maximum(gap,(logp.detach()-st.actions_log_prob[t].flatten()).abs().max())
            loss=-(logp[lanes[t]]*coeff[t])
            grads=torch.autograd.grad(loss,pars)
            result.add_(torch.cat([x.flatten() for x in grads]))
    assert gap==0.,gap.item()
    return result.float()


def wide_paths(actor,st,path,c,*,full_backward=False):
    """Pad only the number of paths in the work list, never the trajectory."""
    n,d=path.shape
    assert 1<=n<=128 and d==32 and path.shape==c.shape
    extra=128-n
    padded=torch.cat((path,path[:1].expand(extra,d)))
    weights=torch.cat((c,c.new_zeros((extra,d))))
    out=score_vectors(actor,st,padded,weights,full_backward=full_backward)
    torch._assert_async((out[n:]==0).all(),'padded path contribution')
    return out[:n].clone()


def prepare(local,p,score,probs,age,task,origin,critic,obs):
    """All covariates fixed before roulette and before observing future noises."""
    prob=probs[:,1:].sum(1).clamp(0.,1.)
    features=torch.stack([age,task,origin,score,prob,critic(obs).detach().flatten(),
                          probs[:,1],origin.double().square()*prob*(1-prob)],1).double()
    return local,p,features


def signed_error(total,ref,gap,mass):
    """A null comparison is exact only for two identically zero vectors."""
    assert total.shape==ref.shape and total.ndim==1 and total.numel()
    assert gap==0. and torch.isfinite(mass).all(),gap.item()
    assert torch.isfinite(ref).all() and torch.isfinite(total).all(),'nonfinite gradient'
    # Use element checks, not a small-norm tolerance or clamped denominator.
    rz=not bool(torch.count_nonzero(ref))
    tz=not bool(torch.count_nonzero(total))
    assert rz==tz,('one-sided zero',rz,tz)
    den=ref.norm()
    delta=(total-ref).norm()
    assert torch.isfinite(den) and torch.isfinite(delta),('bad norm',den.item(),delta.item())
    if rz:
        assert delta.item()==den.item()==0.
        rel=0.  # Explicit convention for an exact null check, flagged below.
    else:
        assert den.item()>0.,'underflow'
        rel=(delta/den).item()
    assert 0.<=rel<.001,(gap.item(),rel,den.item(),delta.item())
    return dict(full_gap=gap.item(),full_relative=rel,both_zero=rz,reference_norm=den.item(),
                difference_norm=delta.item(),nonzero_mass=int(torch.count_nonzero(mass)))


class SignedProbe:
    """Compare a signed sum of virtual paths with exact-width collected log probabilities."""
    def __init__(self,st,seed,*,full_backward=False,evidence=None):
        self.evidence=evidence
        self.seed=seed
        self.tape=[]
        self.full_backward=full_backward
        self.device=st.actions.device
        self.signs=torch.Generator(device=self.device).manual_seed(seed)
        self.mass=torch.zeros_like(st.values[...,0])
        self.total=None
        self.n=0

    @torch.no_grad()
    def accumulate(self,path,c,z):
        assert path.shape==c.shape and len(z)==len(c)
        if self.evidence is not None:
            self.tape.append((path.detach().clone(),c.detach().clone()))
        signs=2*torch.randint(2,(len(c),),device=self.device,generator=self.signs)-1
        if self.total is None:
            self.total=torch.zeros(z.shape[1],device=self.device,dtype=torch.double)
        self.mass.scatter_add_(1,path.T,(c*signs[:,None]).T)
        # Preserve the full-width random draw and the trajectory order. Bound the FP64 workspace.
        for part,sign in zip(z.split(8),signs.split(8),strict=True):
            self.total.add_((part*sign[:,None]).sum(0,dtype=torch.double))
        self.n+=len(c)

    def check(self,actor,st):
        gap=torch.zeros((),device=self.device)
        ref=torch.zeros_like(self.total)
        pars=[p for p in actor.parameters() if p.requires_grad]
        assert self.n and self.mass.shape==(32,4096)
        with torch.enable_grad(),torch.random.fork_rng(devices=[self.device.index] if self.device.type=='cuda' else []):
            for t in range(32):
                actor(st.observations[t],stochastic_output=True)
                logp=actor.get_output_log_prob(st.actions[t]).flatten()
                gap=torch.maximum(gap,(logp.detach()-st.actions_log_prob[t].flatten()).abs().max())
                loss=-(logp*self.mass[t]).sum()
                with (precise() if self.full_backward else nullcontext()):
                    dv=torch.autograd.grad(loss,pars)
                ref.add_(torch.cat([p.flatten() for p in dv]))
        try:
            return dict(**signed_error(self.total,ref,gap,self.mass),paths=self.n)
        except AssertionError:
            if self.evidence is not None:
                self.save_failure(actor,st,ref,gap)
            raise

    @torch.no_grad()
    def save_failure(self,actor,st,ref,gap):
        # Local job data only. Preserve exact coefficients, sign seed and the two gradients.
        def host(y):
            return y.detach().to('cpu',copy=True)
        d=dict(version=1,seed=self.seed,mode=torch.get_float32_matmul_precision(),
               full_backward=self.full_backward,n=self.n,gap=host(gap),mass=host(self.mass),
               total=host(self.total),reference=host(ref),logp=host(st.actions_log_prob),
               actions=host(st.actions),params=[host(v) for v in st.distribution_params],
               observations={k:host(v) for k,v in st.observations.items()},
               actor={k:host(v) for k,v in actor.state_dict().items()},
               tape=[(host(path),host(c)) for path,c in self.tape])
        with self.evidence.open('xb') as f:
            torch.save(d,f)


def measure_cost(alg,event,probe_seed=None):
    from fork_returns import children
    t,p,feats=event
    st=alg.storage
    assert st.step==32 and alg.gamma==.995 and alg.lam==.9
    raw=(st.returns-st.values).squeeze(-1)
    done=st.dones.squeeze(-1)
    rows=children(p.src,p.fan,p.dst)
    ranges=(p.fan-1).cumsum(0)-(p.fan-1)
    probe=SignedProbe(st,probe_seed) if probe_seed is not None else None
    parts=[]
    check=[]
    for k in (2,4):
        group=(p.fan==k).nonzero().flatten()
        if not len(group):
            continue
        src=p.src[group]
        loc=ranges[group,None]+torch.arange(k-1,device=src.device)
        cut=torch.cat((p.dst[:,None],p.keep),1)[loc]
        assert (p.src[p.owner[loc]]==src[:,None]).all()
        saved=[]
        for j in range(0,len(group),8):
            group_ids=group[j:j+8]
            child=rows[group_ids,:k].flatten()
            survivors=cut[j:j+8,:,1:].flatten()
            parent=torch.cat((p.src[group_ids].repeat_interleave(k),survivors))
            dst=torch.cat((child,survivors))
            path,c=coefficient(t,alg.gamma*alg.lam,parent,dst,feats[:,2],raw,done)
            z=wide_paths(alg.actor,st,path,c)
            assert z.shape==(len(dst),1749136) and torch.isfinite(z).all()
            if j==0:
                for at in (1,len(child)):
                    ref=full_oracle(alg.actor,st,path[at],c[at])
                    if probe is not None:
                        tiny=oracle(alg.actor,st,path[at],c[at])
                        sample=wide_paths(alg.actor,st,path[at:at+1],c[at:at+1])[0]
                        eps=ref.norm().clamp_min(1.e-7)
                        gap=(z[at]-sample).norm()/eps
                        print('PATH_WIDTH',t,k,at,((tiny-ref).norm()/eps).item(),
                              ((z[at]-ref).norm()/eps).item(),gap.item(),flush=True)
                        assert gap<.001,gap.item()
                    err=(ref-z[at]).norm()/ref.norm().clamp_min(1.e-7)
                    assert err<.001,err.item()
                    check.append(err.item())
            if probe is not None:
                probe.accumulate(path,c,z)
            g,d=savings(z,k,len(group_ids))
            saved.append(torch.cat((g[:,None],d),1))
            del z
        data=torch.cat(saved)
        parts.append(dict(indices=group.tolist(),source=src.tolist(),slots=rows[group,:k].tolist(),
                          draw=p.drop[loc].tolist(),quartets=cut.tolist(),fan=k,
                          starts=feats[src].tolist(),donors=feats[cut].tolist(),
                          gain=data[:,0].tolist(),cost=data[:,1:].tolist()))
    assert parts and sum(len(d['source']) for d in parts)==len(p.src)
    cross=None
    if probe is not None:
        assert probe.n==len(p.src)+4*len(p.dst)
        cross=probe.check(alg.actor,st)
    return dict(at=t,rows=parts,relative_error=check,probe=cross,
                labels=['age','task','weight','softtime','p','critic','safety','weighted'])
