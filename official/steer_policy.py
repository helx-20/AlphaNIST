"""Apply a bounded mean-only adjustment at inference on a fixed simulated task."""
from pathlib import Path
import torch
from sense_actor import head,coefficients,bounded,FORK,BUNDLE

BASE='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
AMPS={'vplus72':2,'vback72':-2,'vhalf72':1}
IDS=(6,14,13,8,19)


class Adjustment:
    def __init__(self,alg,model,dev,work,key):
        from fork_head import load_frozen
        from sensitivity_read import digest
        assert key in AMPS and digest(model)==BASE
        self.code=key
        self.a=AMPS[key]
        self.critic=alg.critic
        self.critic.load_state_dict(torch.load(model,map_location=dev,weights_only=False)['critic_state_dict'],strict=True)
        self.critic.eval()
        self.risk=load_frozen(work/'anchor85pilot/forkhead76.pt',FORK,dev)['model']
        self.params=head(work/'Sensitivity88v1Sealed.pt',dev)
        self.sd=None

    def reset(self,n,initial):
        assert n==2560
        self.task=torch.arange(5,device=initial.device).repeat_interleave(n//5)
        assert torch.equal(initial.long(),initial.new_tensor(IDS,dtype=torch.long)[self.task])
        self.cost=torch.zeros(n,device=initial.device,dtype=torch.float64)
        self.peak=torch.zeros((),device=initial.device,dtype=torch.float64)
        self.calls=0
        self.live=torch.zeros_like(self.task)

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
        unit,end=bounded(beta,self.cost)
        active=finished==0
        self.cost=torch.where(active,end,self.cost)
        move=self.a*torch.where(active[:,None],unit,0.)
        self.peak=torch.maximum(self.peak,move.square().sum(1).max())
        self.live+=active.long()
        y=a+sd*move.to(a)
        torch._assert_async(torch.isfinite(y).all(),'mean correction')
        return y

    def summary(self,length):
        assert self.calls==375 and torch.equal(self.live,length.clamp_max(350))
        assert self.cost.min()>=0 and self.cost.max()<=.25+1.e-12
        assert self.peak<=self.a**2/64.+1.e-12
        return dict(key=self.code,alpha=self.a,source=BUNDLE,encoder=FORK,sd=self.sd.tolist(),
                    sum=float(self.cost.sum()),limit=float(self.cost.max()),peak=float(self.peak),
                    active=int(self.live.sum()),saturated=int((self.cost>=.25-1.e-12).sum()))


def wrap(src):
    """Keep the pinned evaluator unchanged on disk. Record all extra inputs and the applied budget."""
    edits=[
        ('    actor.eval()',"""    actor.eval()
    global correction
    from steer_policy import Adjustment
    assert five and mixed and five_seconds==15 and factor==.9 and n==2560
    assert os.getenv('FIVE_QUICK')=='1'
    before=torch.cuda.get_rng_state(env.device)
    correction=Adjustment(self.alg,model,env.device,Path.cwd(),os.environ['SENSE_KEY'])
    assert torch.equal(before,torch.cuda.get_rng_state(env.device))"""),
        ('    initial = variant.variant_ids.clone()',"""    initial = variant.variant_ids.clone()
    correction.reset(n,initial)"""),
        ('        a = actor(obs, stochastic_output=True)',"""        a = actor(obs, stochastic_output=True)
        a = correction.adjust(actor,obs,t,length,a)"""),
        ("    d['raw_over_09_10'] = exceed[keep].sum(0).tolist()", """    d['raw_over_09_10'] = exceed[keep].sum(0).tolist()
    d['correction']=correction.summary(length)""")]
    for old,new in edits:
        assert src.count(old)==1
        src=src.replace(old,new)
    return src


if __name__=='__main__':
    from hashlib import sha256
    original=Path(__file__).with_name('evaluate.py')
    assert sha256(original.read_bytes()).hexdigest()=='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
    entry=wrap(original.read_text())
    print('ADJUSTMENT_OPERATOR',sha256(entry.encode()).hexdigest(),flush=True)
    exec(compile(entry,str(original),'exec'),dict(__name__='__main__',__file__=str(original)))
