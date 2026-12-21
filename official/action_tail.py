"""Audit the validation limit on visited observations without changing any actions."""
from pathlib import Path
import math
import torch


def bernoulli(mean,sd,cap):
    """Return diagonal-Gaussian tail probabilities by joint and for their union."""
    d=math.sqrt(2.)*sd
    tail=.5*(torch.erfc((cap-mean)/d)+torch.erfc((cap+mean)/d))
    return torch.cat([tail,1.-(1.-tail).prod(-1,keepdim=True)],-1)


def observed(x,cap):
    z=x.abs()>cap
    return torch.cat([z,z.any(-1,keepdim=True)],-1)


class ActionTail:
    """First episode only. Keep raw, mean-only, model and fixed-scale quantities."""
    def __init__(self,reference,limit,n):
        self.cap=limit.double()
        self.sd=reference.reshape(8)[:7].to(self.cap)
        assert self.cap.shape==self.sd.shape==(7,) and (self.sd>0).all() and (self.cap>0).all()
        self.values=self.cap.new_zeros((n,33))
        self.current=None

    @classmethod
    def from_start(cls,limit,n):
        from state_risk import digest,load
        from search_trial import START
        path=Path(Path('stable.path').read_text().strip())
        assert digest(path)==START
        state=load(path)['actor_state_dict']
        return cls(state['distribution.std_param'],limit,n)

    def add(self,action,actor,alive):
        assert action.shape==(len(self.values),8)
        sd=actor.output_std[:,:7].double()
        if self.current is None:
            self.current=sd[0].clone()
        torch._assert_async(((sd==self.current)&(sd>0)).all(),'expected fixed diagonal scale')
        mean=actor.output_mean[:,:7].double()
        terms=[observed(action[:,:7],self.cap),observed(mean,self.cap),
               bernoulli(mean,sd,self.cap),bernoulli(mean,self.sd,self.cap)]
        self.values[:,0].add_(alive)
        self.values[:,1:].add_(torch.cat(terms,1)*alive[:,None])

    def finish(self,keep,length,actual):
        v=self.values[keep].sum(0).cpu()
        n=int(v[0])
        assert n==int(length[keep].sum()) and v[8]==actual
        assert torch.isfinite(v).all() and 0<=v.min()<=v.max()<=n
        return dict(n=n,actual=v[1:9].long().tolist(),mean_only=v[9:17].long().tolist(),
                    expected=v[17:25].tolist(),fixed_scale=v[25:33].tolist(),
                    scale=self.current.tolist(),reference=self.sd.tolist(),limit=self.cap.tolist())


def aggregate(rows,start,model,limits):
    """Sum counts over all first episodes before computing an action frequency."""
    items=[r['action_tail'] for r in rows]
    n=sum(v['n'] for v in items)
    assert len(items)==8 and n==sum(sum(r['length']) for r in rows)>0
    for v in items:
        assert v['scale']==model and v['reference']==start
        torch.testing.assert_close(torch.tensor(v['limit']),torch.tensor(limits),atol=1.e-6,rtol=1.e-6)
        assert v['limit']==items[0]['limit']
    totals={}
    for k in ('actual','mean_only','expected','fixed_scale'):
        counts=torch.tensor([v[k] for v in items],dtype=torch.double)
        assert counts.shape==(len(items),8) and torch.isfinite(counts).all()
        assert (counts>=0).all() and (counts[:,:7]<=counts[:,-1:]+1.e-8).all()
        assert (counts[:,:7].sum(1)>=counts[:,-1]-1.e-8).all()
        totals[k]=(counts.sum(0)/n).tolist()
    assert abs(totals['actual'][-1]*n-sum(r['raw_over_09_10'][0] for r in rows))<1.e-6
    return dict(actions=n,scale=model,reference=start,limits=items[0]['limit'],rates=totals,
                scale_change_pp=100*(totals['expected'][-1]-totals['fixed_scale'][-1]))
