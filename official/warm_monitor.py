"""Read-only diagnostics for the first full PPO run following value warm-up."""
import json

import torch


class Tracker:
    def __init__(self,seed,limit):
        self.seed=int(seed)
        self.limit=limit.clone()
        self.totals=limit.new_zeros(6,dtype=torch.float64)
        self.count=0
        self.loss=0.

    @torch.no_grad()
    def collect(self,storage):
        # Values at collection vs the full pre-update rollout targets.
        actions=storage.actions
        target=storage.returns.flatten().double()
        error=target-storage.values.flatten().double()
        exceed=(actions[...,:7].abs()>self.limit).any(-1)
        self.count+=target.numel()
        self.totals+=torch.stack((exceed.sum(),target.sum(),target.square().sum(),
                                  error.sum(),error.square().sum(),target.new_ones(())))

    @torch.no_grad()
    def after(self,tick,actor,result):
        self.loss+=float(result[0]['value'])
        if tick%3200:
            return
        over,y,yy,e,ee,num=self.totals.tolist()
        std=actor.state_dict()['distribution.std_param'].detach().double().flatten().tolist()
        rec=dict(seed=self.seed,update=tick//32,actions=self.count,above=int(over),batches=int(num),
                 target=y,target_sq=yy,error=e,error_sq=ee,loss_sum=self.loss,std=std)
        print('WARM_TRACE '+json.dumps(rec,separators=(',',':')),flush=True)
        self.totals.zero_()
        self.count=0
        self.loss=0.


def pool(rows):
    """One window, pooling both workers before centering either variable."""
    assert len(rows)==2 and len({r['seed'] for r in rows})==2
    a,b=rows
    assert a['std']==b['std'] and len(a['std'])==8 and min(a['std'])>0
    assert a['update']==b['update'] and a['batches']==b['batches']==100
    def total(k):
        return sum(r[k] for r in rows)
    n=total('actions')
    var=total('target_sq')/n-(total('target')/n)**2
    mse=total('error_sq')/n
    residual=mse-(total('error')/n)**2
    assert var>0 and residual>=-1e-12 and 0<=total('above')<=n
    return dict(update=a['update'],arm_std=sum(a['std'][:7])/7,gripper_std=a['std'][7],
                actions=n,above=total('above'),over_fraction=total('above')/n,
                value_loss=total('loss_sum')/total('batches'),target_mean=total('target')/n,
                target_var=var,mean_error=total('error')/n,mse=mse,
                explained_variance=1-max(0.,residual)/var)


def read(lines,windows):
    items=[json.loads(x.split(' ',1)[1]) for x in lines if x.startswith('WARM_TRACE ')]
    assert len(items)==2*windows
    out=[]
    for u in range(100,windows*100+1,100):
        rows=[r for r in items if r['update']==u]
        assert sorted(r['seed'] for r in rows)==[66,67]
        assert all(r['actions']==32*4096*100 for r in rows)
        out.append(pool(rows))
    return out
