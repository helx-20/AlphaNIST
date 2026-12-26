"""Shared Gaussian noise only after the first eight independent actions."""
import torch
from action_signal import Contrast


def state(device):
    return torch.cuda.get_rng_state(device) if device.type=='cuda' else torch.get_rng_state()


def affine(mu,sd,eps,mate,copy):
    """Use each lane's policy. Direction is assigned before observing this step's draw."""
    return mu+sd*torch.where(copy[:,None],eps[mate],eps)


class Coupling:
    fields=('birth','live','src_end','dst_end','together','exit','remaining','cross_block')

    def __init__(self,n,ticks,device,tag):
        self.signal=Contrast(n,ticks,device,tag)
        self.n=n
        self.ticks=ticks
        self.index=0
        self.device=torch.device(device)
        self.lane=q=torch.arange(n,device=device)
        self.partner=q.clone()
        self.copy=q<0
        self.birth=torch.zeros_like(q)
        self.fresh=0
        self.ledger=torch.zeros((ticks,len(self.fields)),dtype=torch.long,device=device)
        self.stream=torch.Generator(device=device)
        self.frames=[]
        self.samples=[]
        self.store=set(range(32))|{32,33,63,64,511,512,63999,64000,64008,ticks-1}
        self.zero=torch.zeros((n,8),device=device)
        self.one=torch.ones_like(self.zero)
        self.error=torch.zeros((),device=device)
        self.pending=False

    def bind(self,tick,s,d):
        assert tick==self.index and not self.pending and self.fresh==0
        assert s.shape==d.shape and s.ndim==1 and len(s)>0
        ids=torch.cat((s,d))
        q=self.partner
        torch._assert_async((q[ids]==ids).all(),'already paired')
        q[s],q[d]=d,s
        self.copy[d]=True
        self.birth[ids]=tick
        self.fresh=len(s)
        self.signal.begin(tick,s,d)
        torch._assert_async(((q[ids]!=ids)&(q[q[ids]]==ids)).all(),'repeated lane')
        torch._assert_async((self.copy[d]&~self.copy[s]).all(),'invalid direction')

    def act(self,tick,alg,call,obs,roots,age):
        assert self.index==tick<self.ticks and not self.pending
        self.pending=True
        q=self.partner
        c=self.copy
        torch._assert_async(((~c)|((roots==roots[q])&(age==age[q]))).all(),'pair drift')
        before=state(self.device)
        action=call(obs)
        after=state(self.device)
        tx=alg.transition
        mu,sd=tx.distribution_params
        assert action.shape==mu.shape==sd.shape==(self.n,8)
        assert action.dtype==mu.dtype==sd.dtype==torch.float32
        assert tx.actions.data_ptr()==action.data_ptr() and not action.requires_grad
        eps=torch.normal(self.zero,self.one,generator=self.stream.set_state(before))
        assert torch.equal(self.stream.get_state(),after)
        torch._assert_async(((sd>0)&torch.isfinite(action)&(action==mu+sd*eps)).all(),'unexpected draw')
        shared=c&(tick-self.birth>=8) if self.signal.shared else c&False
        corrected=affine(mu,sd,eps,q,shared)
        torch._assert_async((torch.isfinite(corrected)&torch.where(shared[:,None],corrected==mu+sd*eps[q],
                                                                  corrected==action)).all(),'coupling')
        action.copy_(corrected)
        tx.actions_log_prob=alg.actor.get_output_log_prob(action).detach()
        logp=tx.actions_log_prob.reshape(-1)
        expected=torch.distributions.Normal(mu,sd,validate_args=False).log_prob(action).sum(-1)
        assert logp.shape==expected.shape==(self.n,)
        self.error=torch.maximum(self.error,(logp-expected).abs().max())
        torch._assert_async(self.error<2.e-5,'paired log probability')
        assert torch.equal(state(self.device),after)
        self.frames.append((action.clone(),logp.clone(),mu.clone(),sd.clone()))
        if tick in self.store:
            self.samples.append(dict(tick=tick,before=before.clone(),after=after.clone(),partner=q.clone(),
                                     copy=c.clone(),shared=shared.clone(),eps=eps,action=action.clone(),logp=logp.clone(),
                                     mu=mu.clone(),sd=sd.clone()))
        return action

    def release(self,tick,done):
        assert tick==self.index+1 and self.pending
        assert done.shape==(self.n,) and done.dtype==torch.bool
        q,c=self.partner,self.copy
        hit=done[q]
        finish=done|hit
        source=c&hit
        dest=c&done
        exits=c&finish
        alive=c&~finish
        check=(c&(self.birth<self.index)) if self.index%32==0 else c&False
        row=self.ledger[self.index]
        row[0]=self.fresh
        row[1:]=torch.stack([m.sum() for m in [c,source,dest,source&dest,exits,alive,check]])
        self.partner=torch.where(finish,self.lane,q)
        self.copy=alive
        self.index=tick
        self.pending=False
        self.fresh=0

    def check_storage(self,tick,storage):
        assert tick==self.index and not self.pending and tick%32==0 and len(self.frames)==32
        acts,logp,mu,sd=map(torch.stack,zip(*self.frames,strict=True))
        self.frames.clear()
        fields=[storage.actions,storage.actions_log_prob.reshape(32,self.n),*storage.distribution_params]
        for a,b in zip(fields,(acts,logp,mu,sd),strict=True):
            assert a.shape==b.shape
            torch._assert_async((a==b).all(),'stored policy output differs')

    def data(self):
        assert self.index==self.ticks and not self.pending and not self.frames and self.fresh==0
        z=self.ledger.cpu()
        b,n,s,d,both,e,r,h=z.T
        assert torch.equal(e,s+d-both)
        assert torch.equal(r,n-e) and torch.equal((b-e).cumsum(0),r)
        assert torch.equal(h,torch.where(torch.arange(len(n))%32==0,n-b,0))
        assert int(r[-1])==int(self.copy.sum())
        return dict(fields=self.fields,ticks=self.ticks,lanes=self.n,ledger=z,
                    error=float(self.error),samples=[{k:v.cpu() if torch.is_tensor(v) else v
                    for k,v in t.items()} for t in self.samples])

    def save(self,folder,seed,count):
        z=self.data()
        assert int(z['ledger'][:,0].sum())==count
        z['seed']=seed
        z['contrast']=self.signal.export()
        with (folder/f'action-{seed}.pt').open('xb') as f:
            torch.save(z,f)
        print('ACTION_PAIR',seed,self.ticks,count,int(z['ledger'][:,1].sum()),int(z['ledger'][-1,6]),
              z['error'],flush=True)
