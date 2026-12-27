"""Three independent nomination histories on the same continuing simulation."""
from stream_order import Stream,Event,FULL,FIRST,STOP,REF,ROOM
from loan_order import new_count
import torch

NAMES=('action','risk','net')
PILOT=52910
FORMAL=(('First',52100),('Second',52196),('Third',52292))
LAST=FIRST+32
CHECK=tuple(range(8,LAST,8))
CLOCK=tuple(range(FIRST,LAST,8))
LIMIT=40
assert FIRST==352 and LAST<=STOP and REF==256 and 4*len(NAMES)*LIMIT<=ROOM==512


class VarianceOrder(Stream):
    def __init__(self,order,index,rank,early,*,source):
        assert early==8 and source=='new8'
        super().__init__(order,index,rank,early)
        self.methods=NAMES
        self.last=self.last[:,:len(NAMES)].clone()

    def choose(self,t,age,z):
        assert t==CHECK[self.i] and age.shape==(FULL,) and z.shape==(FULL,len(NAMES))
        assert z.dtype==torch.double and torch.isfinite(z).all()
        pool=self.pool
        a=age[pool].long()
        assert (a>=0).all() and (a<=min(t,349)).all()
        birth=t-a
        last=self.last[pool]
        assert (last<=birth[:,None]).all()
        fresh=int((a==0).sum())
        k=min(LIMIT,fresh//2)
        free=(last!=birth[:,None])&((a>=8)&(a<=128))[:,None]
        use=torch.zeros_like(free)
        ties=[]
        eligible=[]
        for j in range(len(NAMES)):
            fit=torch.where(free[:,j])[0]
            score=z[pool[fit],j]
            seq=score.argsort(descending=True,stable=True)
            eligible.append(len(fit))
            ties.append(bool(0<k<len(fit) and score[seq[k-1]]==score[seq[k]]))
            top=seq[:k]
            use[fit[top[score[top]>0.]],j]=True
        self.last[pool]=torch.where(use,birth[:,None],last)
        counts=use.sum(0).tolist()
        assert all(counts[j]==min(k,eligible[j]) for j in (0,1))
        assert counts[2]<=min(k,eligible[2])
        self.diag=dict(eligible=eligible,ties=ties)
        mask=use.any(1)
        s=pool[mask]
        stop=self.cursor+(len(s) if t>=FIRST else 0)
        assert stop<=len(CLOCK)*len(NAMES)*LIMIT
        d=self.order[REF+self.cursor:REF+stop]
        self.cursor=stop
        self.i+=1
        return Event(t,s,d,use[mask],a[mask],fresh,k,counts)

    def finish(self):
        assert self.i==len(CHECK) and self.cursor<=ROOM
        return self.cursor


def priorities(p,q,h,d,w):
    from refit_head import PRICE
    assert p.shape==q.shape==h.shape==d.shape==w.shape
    assert h.dtype==d.dtype==q.dtype==torch.double
    a=p.double()
    assert ((a>=0.)&(a<=1.)&(q>=0.)&(h>0.)&(d>=1.)&(d<=350.)&(w>0.)&(w<2.097)).all()
    return torch.stack((1.+1.e6*q,1.+a*(1.-a),w.double().square()*h-PRICE*d),1)


def decide(alg,obs,head,rule,t,age,w,audit,*,sensor,acc):
    from fork_head import representation,predict_xy
    from refit_head import extend
    from sense_actor import coefficients
    from focus_live import ordered
    old,new=head
    cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
    x=torch.cat((obs['policy'],cloud),1)
    assert x.shape==(FULL,294) and not alg.critic.is_recurrent and not alg.actor.is_recurrent
    value=alg.critic(obs).flatten()
    mu=alg.actor(obs,stochastic_output=False).detach()
    task=acc.sampled_cells.long()%5
    state=representation(old['model'],x,value,age)
    pred=predict_xy(new['params'],extend(state,age))
    b=coefficients(sensor,x[:,:150],mu,value,state[:,256:258],age,task)
    p=state[:,258]
    q=b.square().sum(1)
    z=priorities(p,q,pred[:,0],pred[:,1],w)
    risk,action=ordered('riskmean',p,b)
    assert torch.equal(z[:,0],action) and torch.equal(z[:,1],risk)
    pick=rule.choose(t,age,z)
    item=dict(t=t,src=pick.source.cpu(),dst=pick.destination.cpu(),use=pick.membership.cpu(),
              ages=pick.ages.cpu(),fresh=pick.fresh,k=pick.k,taken=pick.taken,
              pred=pred.cpu(),scores=z.cpu(),risk=p.cpu(),norm=q.cpu(),**rule.diag)
    if audit:
        item.update(x=x.cpu(),value=value.cpu(),mu=mu.cpu(),task=task.cpu(),beta=b.cpu(),age=age.cpu())
    return pick,item
