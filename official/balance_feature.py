"""Feature sketches for partitioning and an independent, fixed-denominator sum check."""
import torch
import torch.distributed as dist


class Pool:
    # Only isolated frozen runs use these host copies. No writes to training storage on disk.
    def __init__(self):
        self.count=0
        self.bank={}

    def entries(self,st,draw):
        for k in ('actions','values','returns','actions_log_prob','dones','rewards'):
            yield k,getattr(st,k)
        for k in sorted(st.observations.keys()):
            yield 'obs_'+k,st.observations[k]
        for i,z in enumerate(st.distribution_params):
            yield 'parm_'+str(i),z
        for k in ('weights','tasks','failed'):
            yield k,getattr(draw,k)

    @torch.no_grad()
    def keep(self,st,draw):
        t,n=draw.weights.shape
        if not self.count:
            self.n=n
            self.t=t
        assert self.count<4 and st.step==t==self.t==draw.cursor and self.n==n and draw.loss
        for k,x in self.entries(st,draw):
            assert x.shape[:2]==(t,n)
            if self.count==0:
                self.bank[k]=torch.empty((4*n,t,*x.shape[2:]),dtype=x.dtype,device='cpu')
            self.bank[k][self.count*n:(self.count+1)*n].copy_(x.transpose(0,1).contiguous())
        self.count+=1
        if self.count==4:
            w=self.bank['weights'].double()
            assert torch.isfinite(w).all() and w.min()>0
            a=self.bank['returns']-self.bank['values']
            assert a.shape==(4*n,t,1) and torch.isfinite(a).all()
            self.sd=float(a.std()+1e-8)
            self.avg=float(a.mean())
            self.mass=float(w.mean())
            assert self.sd>1e-8

    @torch.no_grad()
    def replay(self,st,draw,ids):
        assert self.count==4 and len(ids)==self.n and draw.loss
        ix=torch.as_tensor(ids,dtype=torch.long,device='cpu')
        assert len(ix.unique())==self.n and ix.min()>=0 and ix.max()<4*self.n
        for k,x in self.entries(st,draw):
            y=self.bank[k].index_select(0,ix)
            x.copy_(y.to(x.device).transpose(0,1))
        raw=st.returns-st.values
        st.advantages.copy_((raw-raw.mean())/(raw.std()+1e-8))
        draw.cursor=st.step=self.t

    @torch.no_grad()
    def aux(self):
        w=self.bank['weights'].double()
        a=(self.bank['returns']-self.bank['values']).double().squeeze(-1)
        t=self.bank['tasks']
        assert t.min()>=0 and t.max()<=4
        task=torch.stack([(t==i).sum(1).double() for i in range(5)],1)
        return torch.cat([w.sum(1,keepdim=True),a.sum(1,keepdim=True),a.square().sum(1,keepdim=True),task],1)


def basis(x,rank):
    # A fixed subspace per layer and card, fitted once on the first frame of the pool.
    if rank>=x.shape[1]:
        return torch.eye(x.shape[1],device=x.device,dtype=x.dtype)
    assert len(x)>=rank
    _,_,v=torch.pca_lowrank(x,q=rank,center=False,niter=2)
    torch._assert_async(((v.T@v-torch.eye(rank,device=x.device)).abs().max()<.001),'bad basis')
    return v


class Feature:
    def __init__(self,actor):
        self.layers=[l for l in actor.modules() if isinstance(l,torch.nn.Linear)]
        self.std=actor.distribution.std_param
        assert len(self.layers)>=1 and self.std.shape==(8,)
        assert all(l.bias is not None for l in self.layers)
        self.basis={}
        self.parts={}
        self.dev=self.std.device
        self.handles=[]

    def save(self,layer,inputs,output):
        assert layer not in self.parts and len(inputs)==1 and output.ndim==2
        self.parts[layer]=(inputs[0].detach(),output)

    @torch.no_grad()
    def at(self,m,dy):
        x=self.parts[m][0]
        x=torch.cat((x,x.new_ones((x.shape[0],1))),1)
        assert len(x)==len(dy) and dy.shape[1]==m.out_features
        if m not in self.basis:
            v=basis(x*dy.norm(dim=1,keepdim=True),96 if m.out_features==8 else 16)
            u=basis(dy*x.norm(dim=1,keepdim=True),32)
            self.basis[m]=u,v
        u,v=self.basis[m]
        return ((dy@u).unsqueeze(2)*(x@v).unsqueeze(1)).flatten(1)

    @torch.no_grad()
    def check(self,pars,vals,z,size):
        direct=dict(zip(pars,vals,strict=True))
        out=[]
        for m in self.layers:
            u,v=self.basis[m]
            g=torch.cat((direct[m.weight],direct[m.bias][:,None]),dim=1)
            out.append((u.T@g@v).flatten())
        y=torch.cat([*out,direct[self.std]])
        ref=z.mean(0)
        err=(ref-y).norm()/(y.norm()+1e-20)
        assert len(z)==size and torch.isfinite(z).all() and err<.001,float(err)
        return float(err)

    def fixed(self,alg,draw,pool,need):
        st=alg.storage
        pars=[p for p in alg.actor.parameters() if p.requires_grad]
        assert not self.handles and not self.parts and len(pars)>0
        if need:
            self.handles=[m.register_forward_hook(self.save) for m in self.layers]
        try:
            with torch.enable_grad(),torch.random.fork_rng(devices=[self.dev.index] if self.dev.type=='cuda' else []):
                vals=[torch.zeros_like(p) for p in pars]
                pieces=None
                for t in range(pool.t):
                    alg.actor(st.observations[t],stochastic_output=True)
                    ll=alg.actor.get_output_log_prob(st.actions[t]).flatten()
                    assert torch.equal(ll.detach(),st.actions_log_prob[t].flatten())
                    a=(st.returns[t].flatten()-st.values[t].flatten()-pool.avg)/pool.sd
                    w=(draw.weights[t].double()/pool.mass).float()
                    s=-(a*ll+alg.entropy_coef*alg.actor.output_entropy.flatten())*w
                    assert s.shape==(pool.n,)
                    extra=[self.parts[m][1] for m in self.layers] if need else []
                    got=torch.autograd.grad(s.sum(),pars+extra)
                    for r,v in zip(vals,got[:len(pars)],strict=True):
                        r.add_(v,alpha=1/(pool.n*pool.t))
                    if need:
                        ds=[self.at(m,g) for m,g in zip(self.layers,got[len(pars):],strict=True)]
                        mu=alg.actor.output_mean.detach()
                        sigma=alg.actor.output_std.detach()
                        torch._assert_async((sigma==self.std.detach()).all(),'unexpected Gaussian scale')
                        eps=(st.actions[t]-mu)/sigma
                        dc=-w[:,None]*((eps.square()-1)*a[:,None]+alg.entropy_coef)/sigma
                        if pieces is None:
                            pieces=[*ds,dc]
                        else:
                            for out,inc in zip(pieces,(*ds,dc),strict=True):
                                out.add_(inc)
                        self.parts.clear()
            g=torch.cat([v.flatten() for v in vals])
            assert torch.isfinite(g).all()
            if need:
                z=torch.cat(pieces,1)/pool.t
                err=self.check(pars,vals,z,pool.n)
                return g,z.cpu(),err
            return g,None,None
        finally:
            for h in self.handles:
                h.remove()
            self.handles=[]
            self.parts.clear()
