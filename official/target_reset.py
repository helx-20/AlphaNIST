"""Training proposals for five equally likely tasks and uniform starts within each."""
import torch


def probabilities(cells,high=None,*,mix=.5,strong=False):
    """Construct joint target p and proposal q for a rank-local catalog."""
    if not (mix==.75 if strong else 0<=mix<=.5):
        raise ValueError('Unexpected proposal mass')
    task=cells.long()%5
    if cells.ndim!=1 or not len(cells) or (cells<0).any():
        raise ValueError('Expected a vector of assigned cells')
    counts=torch.bincount(task,minlength=5)
    if (counts<1).any():
        raise ValueError('Missing task')
    p=.2/counts[task].double()
    q=p.clone()
    if high is not None:
        if high.shape!=p.shape or not (torch.isfinite(high)&(high>=0)).all():
            raise ValueError('Invalid high-risk proposal')
        h=high.double()
        z=torch.zeros(5,dtype=p.dtype,device=p.device).scatter_add_(0,task,h)
        if (z<=0).any():
            raise ValueError('Missing high-risk support')
        q=(1-mix)*p+(.2*mix)*h/z[task]
    for prob in (p,q):
        mass=prob.new_zeros(5).scatter_add_(0,task,prob)
        torch.testing.assert_close(mass,torch.full_like(mass,.2),rtol=0,atol=1e-12)
    assert ((q>=(1-mix)*p)&(p>0)).all()
    return p,q


class TestStarts:
    """Use a private random stream indexed by reset order, independent of reset batches."""
    __test__=False
    def __init__(self,cells,seed,high=None,*,mix=.5):
        self.seed=seed
        self.task=cells.long()%5
        self.p,self.q=probabilities(cells,high,mix=mix)
        self.ratio=(self.p/self.q).float()
        self.order=self.task.argsort(stable=True)
        self.cdf=self.q[self.order].cumsum(0)
        assert (self.cdf.diff()>0).all() and abs(self.cdf[-1].item()-1)<1e-10
        self.cdf[-1]=1.
        self.guided=high is not None
        self.generator=torch.Generator(device=cells.device).manual_seed(seed)
        self.counts=torch.zeros_like(cells,dtype=torch.long)
        self.buffer=self.counts[:0]
        self.total=0

    def draw(self,n):
        if not (0<=n<=65536):
            raise ValueError('Unexpected number of lanes')
        if len(self.buffer)<n:
            u=torch.rand(65536,device=self.q.device,dtype=torch.float64,generator=self.generator)
            next_ids=self.order[torch.searchsorted(self.cdf,u,right=True)]
            self.buffer=torch.cat((self.buffer,next_ids))
        slots,self.buffer=self.buffer[:n],self.buffer[n:]
        self.total+=n
        self.counts.index_add_(0,slots,torch.ones_like(slots))
        return slots

    def attach(self,acc,tickets=None,*,record_weight=True):
        """Inject a fresh explicit request on every reset including the first one."""
        reset=acc._sampler.reset
        if self.guided and record_weight:
            acc.episode_ratio=torch.ones_like(acc.sampled_slots,dtype=torch.float32)
        def explicit(*,env_ids):
            ids=self.draw(len(env_ids))
            if tickets is not None:
                tickets[env_ids]=torch.arange(self.total-len(env_ids),self.total,device=ids.device)
            requests=torch.zeros_like(acc.sampled_slots)
            requests[env_ids]=ids.to(requests.dtype)
            result=reset(env_ids=env_ids,state_ids=requests)
            actual=result.torch if hasattr(result,'torch') else result
            torch._assert_async((actual[env_ids]==ids).all(),'Requested slots differ from assignments')
            if self.guided and record_weight:
                acc.episode_ratio[env_ids]=self.ratio[ids]
            return result
        acc._sampler.reset=explicit
        return reset

    def audit(self):
        hits=self.counts
        total=hits.sum()
        assert total==self.total and self.total>0
        def by_task(v):
            return v.new_zeros(5).scatter_add_(0,self.task,v).tolist()
        w=self.p/self.q
        return dict(seed=self.seed,total=self.total,draws=by_task(hits),
                    weighted_draws=by_task(hits*w),unique=by_task((hits>0).long()),
                    slots=by_task(torch.ones_like(hits)),p=by_task(self.p),q=by_task(self.q),
                    min_w=float(w.min()),max_w=float(w.max()),
                    reset_ess=float((hits*w).sum().square()/(hits*w.square()).sum()),
                    expected_relative_ess=float(1/(self.q*w.square()).sum()))
