"""Execute the 72k per-state target at native noise. The old running sum is for reporting only."""
from pathlib import Path
import torch
import steer_policy as original
from sense_actor import BUNDLE,FORK,coefficients,bounded

BASE=original.BASE
AMPS={'vgoal72':2}


class Adjustment(original.Adjustment):
    def __init__(self,alg,model,dev,work,key):
        assert key in AMPS and AMPS[key]==original.AMPS['vplus72']
        super().__init__(alg,model,dev,work,'vplus72')
        self.code=key

    def reset(self,n,initial):
        super().reset(n,initial)
        self.shadow=torch.zeros_like(self.cost)
        self.first=torch.zeros_like(self.task)

    def advance(self,beta,active,t):
        assert 0<=t<350 and active.dtype==torch.bool
        free,step=bounded(beta,torch.zeros_like(self.cost))
        _,end=bounded(beta,self.shadow)
        # Both costs are measured before multiplying the vector by two.
        short=(step>(.25-self.shadow).clamp_min(0.))&active
        self.first=torch.where(short&(self.first==0),t+1,self.first)
        self.shadow=torch.where(active,end,self.shadow)
        self.cost+=torch.where(active,step,0.)
        return free

    def adjust(self,actor,obs,t,finished,a):
        """The shift depends on the original mean, state and past budget, never this draw."""
        from fork_head import representation
        assert self.calls==t
        self.calls+=1
        if t>=350:
            return a
        mu=actor.output_mean
        sd=actor.output_std
        if self.sd is None:
            self.sd=sd[0].clone()
        torch._assert_async(((sd==self.sd)&(sd>0.)).all(),'policy noise changed')
        age=torch.full_like(self.task,t)
        v=self.critic(obs).flatten()
        cloud=obs['perception'].reshape(len(a),768,3)[:,::16].flatten(1)
        risk=representation(self.risk,torch.cat((obs['policy'],cloud),1),v,age)[:,256:258]
        beta=coefficients(self.params,obs['policy'],mu,v,risk,age,self.task)
        active=finished==0
        unit=self.advance(beta,active,t)
        move=self.a*torch.where(active[:,None],unit,0.)
        self.peak=torch.maximum(self.peak,move.square().sum(1).max())
        self.live+=active.long()
        y=a+sd*move.to(a)
        torch._assert_async(torch.isfinite(y).all(),'mean correction')
        return y

    def summary(self,length):
        assert self.calls==375 and torch.equal(self.live,length.clamp_max(350))
        assert (self.first>=0).all() and (self.first<=self.live).all()
        assert (self.cost>=0).all() and (self.cost<=self.live.double()/64.+1.e-12).all()
        assert self.peak<=self.a**2/64.+1.e-12
        torch.testing.assert_close(self.shadow,self.cost.clamp_max(.25),atol=1.e-12,rtol=0.)
        assert ((self.first==0)|(self.shadow>=.25-1.e-12)).all()
        return dict(key=self.code,alpha=self.a,source=BUNDLE,encoder=FORK,sd=self.sd.tolist(),
                    sum=float(self.cost.sum()),limit=float(self.cost.max()),peak=float(self.peak),
                    active=int(self.live.sum()),saturated=int((self.cost>=.25-1.e-12).sum()),
                    first=self.first.tolist(),extra=float((self.cost-self.shadow).sum()))


def wrap(src):
    old=original.wrap(src)
    line='from steer_policy import Adjustment'
    assert old.count(line)==1
    return old.replace(line,'from target_policy import Adjustment')


if __name__=='__main__':
    from hashlib import sha256
    source=Path(__file__).with_name('evaluate.py')
    assert sha256(source.read_bytes()).hexdigest()=='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
    entry=wrap(source.read_text())
    print('ADJUSTMENT_OPERATOR',sha256(entry.encode()).hexdigest(),flush=True)
    exec(compile(entry,str(source),'exec'),dict(__name__='__main__',__file__=str(source)))
