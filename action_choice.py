"""Single importance-sampled action proposal per episode. No simulator changes."""
import math
import torch
from step_model import StepRisk, ROOT, BASE, digest, NEG_KEEP


def probabilities(score, floor=.2):
    k=score.shape[-1]
    total=score.sum(-1,keepdim=True)
    return floor/k+(1-floor)*torch.where(total>0,score/total.clamp_min(1e-30),1./k)


def exponential(raw, beta=36., floor=.2):
    return floor/raw.shape[-1]+(1-floor)*torch.softmax(beta*raw,dim=-1)


def segment_weights(ratios,done):
    # Propagate a later choice back through GAE within this rollout only.
    weights=ratios.clone()
    for i in range(len(weights)-2,-1,-1):
        weights[i]=torch.where(done[i].bool(),ratios[i],weights[i+1])
    return weights


def load_net(dev):
    state=torch.load(ROOT/"step.pt",map_location=dev,weights_only=True)
    assert state["nominal"]==digest(BASE) and state["neg_keep"]==NEG_KEEP
    net=StepRisk().to(dev)
    net.load_state_dict(state["model"],strict=True)
    return net.eval().requires_grad_(False),state["threshold"]


class ActionChoice:
    def __init__(self,n,dev,beta=None):
        self.beta=beta
        self.events=[]
        self.net,self.threshold=load_net(dev)
        self.used=torch.zeros(n,dtype=torch.bool,device=dev)
        self.age=torch.zeros(n,dtype=torch.long,device=dev)
        self.weight=torch.ones(n,device=dev)
        self.total=0
        self.gap=0.
        self.draw_sum=0.

    @torch.no_grad()
    def choose(self,dist,pts,prop):
        candidates=dist.sample((8,)).transpose(0,1)
        obs=torch.cat((pts,prop),-1)[:,None].expand(-1,8,-1)
        x=torch.cat((obs,candidates),-1)
        if self.beta is None:
            score=self.net.score(x)
            proposal=probabilities(score)
        else:
            logits=self.net(x)
            delta=logits[...,1]-logits[...,0]
            score=torch.sigmoid(delta+math.log(NEG_KEEP))
            proposal=exponential(delta.sigmoid(),self.beta)
        trigger=(~self.used)&(self.age>0)&(score.amax(1)>=self.threshold)
        q=torch.where(trigger[:,None],proposal,1./8)
        q=q/q.sum(1,keepdim=True)
        i=torch.multinomial(q,1)
        w=1/(8*q.gather(1,i).flatten())
        if self.beta is not None:
            self.events.append(torch.stack((self.age.float(),trigger.float(),w,
                               8*q.amax(1),i.flatten().float()),1).cpu())
        self.weight=torch.where(trigger,w,self.weight)
        self.total+=int(trigger.sum())
        self.gap+=float((score.amax(1)-score.amin(1))[trigger].sum())
        self.draw_sum+=float(w[trigger].sum())
        self.used|=trigger
        self.age+=1
        return candidates.gather(1,i[:,:,None].expand(-1,1,8)).squeeze(1),self.weight.clone()

    def finish(self,done):
        ids=torch.as_tensor(done,device=self.age.device,dtype=torch.bool)
        self.used[ids]=False
        self.age[ids]=0
        self.weight[ids]=1.
