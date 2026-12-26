"""Action-only contrast on the independent prefix. No change to rewards, GAE returns or value loss."""
import torch


ARMS={'warnbase':(False,False), 'warntail':(True,False),
      'warnloss':(False,True), 'warnpair':(True,True)}
BETA=4.
FIELDS=('pairs','closed2','closed1','open2','different_closed','source_steps','copy_steps',
        'absolute_difference','squared_difference','absolute_bonus','base_absolute','base_squared',
        'bonus_squared','sign_reversals','prefix_positive','prefix_negative','prefix_zero')


def middle(p):
    x=p.double()
    torch._assert_async(((0<=x)&(x<=1)).all(),'risk range')
    return 1.+x*(1.-x)


def prefix(mark,remaining,left,lanes):
    """mark: [-1 live, 0 failed, 1 clean]. Ignore any further resets."""
    assert left in (8,16,24,32) and len(mark)==32
    assert lanes.ndim==2 and lanes.shape[1]==2
    end=mark[32-left:,lanes]
    seen=end>=0
    first=seen.float().argmax(0)
    closed=seen.any(0)
    valid=torch.where(closed,first+1,left).clamp_max(8)
    observed=end.gather(0,first[None]).squeeze(0)
    y=torch.where(closed,observed.to(remaining),remaining[lanes])
    t=torch.arange(8,device=lanes.device)
    active=(t[:,None,None]<valid)
    diff=y[:,0]-y[:,1]
    return closed,active,diff


def adjust(advantages,mark,remaining,t,lanes,bonus):
    assert t in (0,8,16,24)
    assert advantages.shape==(*mark.shape,1) and remaining.shape==mark.shape[1:]
    closed,live,diff=prefix(mark,remaining,32-t,lanes)
    pair=torch.stack((diff,-diff),-1)
    plane=advantages[t:t+8,:,0]
    base=plane[:,lanes]
    add=pair[None]*live*(BETA if bonus else 0.)
    after=base+add
    if bonus:
        plane[:,lanes]=after
    c=closed.sum(1)
    a=base*live
    return torch.stack([
        (c>=0).sum(),(c==2).sum(),(c==1).sum(),(c==0).sum(),((c==2)&(diff!=0)).sum(),
        live[:,:,0].sum(),live[:,:,1].sum(),diff.abs().sum(),diff.square().sum(),add.abs().sum(),
        a.abs().sum(),a.square().sum(),add.square().sum(),((base*after)<0).sum(),
        (a>0).sum(),(a<0).sum(),((a==0)&live).sum()]).double()


class Contrast:
    def __init__(self,n,ticks,device,tag):
        self.tag=tag
        self.shared,self.bonus=ARMS[tag]
        self.n=n
        self.ticks=ticks
        assert ticks%32==0
        self.clock=0
        self.blocks=0
        self.mark=torch.empty(32,n,device=device,dtype=torch.int8)
        self.log=torch.zeros(ticks//32,4,len(FIELDS),device=device,dtype=torch.float64)
        self.pairs={}
        self.examples=[]

    def begin(self,t,s,d):
        assert t==self.clock and t%8==0 and t%32 not in self.pairs
        assert len(s)==len(d)>0
        self.pairs[t%32]=torch.stack((s,d),1)

    def end(self,t,done,clean):
        assert t==self.clock+1 and self.clock//32==self.blocks
        assert done.shape==clean.shape==(self.n,)
        self.mark[self.clock%32]=torch.where(done,clean.to(torch.int8),-1)
        self.clock=t

    @torch.inference_mode()
    def finish(self,obs,storage,net):
        from fork_head import representation
        assert self.clock==32*(self.blocks+1)
        cloud=obs['perception'].reshape(self.n,768,3)[:,::16].flatten(1)
        x=torch.cat([obs['policy'],cloud],1)
        dummy=x[:,0]*0.
        p=representation(net,x,dummy,dummy)[:,258].float()
        torch._assert_async(((0<=p)&(p<=1)).all(),'terminal forecast')
        return self.apply(storage.advantages,1.-p)

    def apply(self,adv,remaining):
        b=self.blocks
        assert self.clock==(b+1)*32
        keep=b in (0,1,15,self.ticks//32-1,1999,2000)
        if keep:
            row=dict(block=b,mark=self.mark.clone(),u=remaining.clone(),lanes=self.pairs.copy(),
                     before=adv.clone())
        for t,lanes in self.pairs.items():
            self.log[b,t//8]=adjust(adv,self.mark,remaining,t,lanes,self.bonus)
        torch._assert_async(torch.isfinite(adv).all(),'invalid paired signal')
        if keep:
            row['after']=adv.clone()
            self.examples.append(row)
        self.pairs.clear()
        self.blocks+=1

    def export(self):
        assert not self.pairs and self.clock==self.ticks==32*self.blocks
        def cpu(r):
            if isinstance(r,dict):
                return {k:cpu(x) for k,x in r.items()}
            return r.cpu() if torch.is_tensor(r) else r
        return dict(tag=self.tag,beta=BETA,shared=self.shared,bonus=self.bonus,
                    columns=FIELDS,rows=self.log.cpu(),examples=[cpu(r) for r in self.examples])
