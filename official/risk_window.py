"""Training draws before PPO minibatch resampling. Aggregate sums across ranks first."""
import torch


class RiskWindow:
    def __init__(self,device,support=None,*,max_weight=2.):
        self.max_weight=max_weight
        self.support=support
        self.groups=torch.zeros((10,3),device=device,dtype=torch.long) if support is not None else None
        self.sums=torch.zeros((5,8),device=device,dtype=torch.float64)
        self.minimum=torch.full((5,),torch.inf,device=device,dtype=torch.float64)

    def add(self,cells,w,done,clean_success,slots=None):
        task=cells%5
        w=w.double()
        fail=done & ~clean_success
        torch._assert_async(((cells>=0)&(w>0)&(w<=self.max_weight+1e-5)).all(),'invalid pre-step assignment')
        if self.groups is not None:
            group=task+5*self.support[slots].long()
            self.groups.index_add_(0,group,torch.stack((torch.ones_like(done),done,fail),1).long())
        v=torch.stack((torch.ones_like(w),w,w*w,done,done*w,done*w*w,fail,fail*w),1)
        self.sums.index_add_(0,task,v)
        self.minimum.scatter_reduce_(0,task,w,reduce='amin')

    def flush(self,ticks,multi,primary):
        if multi:
            import torch.distributed as dist
            dist.all_reduce(self.sums)
            dist.all_reduce(self.minimum,op=dist.ReduceOp.MIN)
        if self.groups is not None:
            if multi:
                dist.all_reduce(self.groups)
            if primary:
                torch.testing.assert_close(self.groups.view(2,5,3).sum(0),self.sums[:,[0,3,6]].long())
                print('RISK_SUPPORT',ticks,self.groups.view(2,5,3).tolist(),flush=True)
            self.groups.zero_()
        if primary:
            print('RISK_WINDOW',ticks,report(self.sums.tolist(),self.minimum.tolist()),flush=True)
        self.sums.zero_()
        self.minimum.fill_(torch.inf)


def report(rows,mins):
    def div(a,b):
        return a/b if b else None
    result=[]
    for (n,s,s2,d,t,t2,f,g),low in zip(rows,mins,strict=True):
        result.append(dict(steps=n,weighted_steps=s,done=d,failed=f,weighted_failed=g,
                           raw10k=div(10000*f,n),weighted10k=div(10000*g,n),
                           normalized10k=div(10000*g,s),step_ess=div(s*s,s2),
                           done_ess=div(t*t,t2),mean_w=div(s,n),min_w=low if n else None))
    return result
