"""One independently jittered draw per stratum, shuffled among same-step resets."""
import numpy as np
import torch

STRATA=('strata','stratarisk')
MATCHED_STRATA={'bandstrata':'bandtotal','taskstrata':'bytask'}
STRATIFIED=(*STRATA,*MATCHED_STRATA)
SHUFFLE=3700000


def ordering(cells,p,q,method):
    # Compute each permutation on the CPU once when the proposal changes.
    assert method in STRATIFIED and cells.ndim==1 and cells.shape==p.shape==q.shape
    assert cells.device.type==p.device.type==q.device.type=='cpu'
    if method=='strata':
        assert torch.equal(p,q)
        key=cells.long()//5
    else:
        key=q/p
    by=key.argsort(stable=True)
    return by[(cells[by]%5).argsort(stable=True)]


class ResetStrata:
    def __init__(self,cells,p,method,seed):
        self.method=method
        self.seed=seed+SHUFFLE
        self.device=p.device
        self.cells=cells
        self.p=p.cpu().clone()
        self.order=ordering(cells,self.p,self.p,method).to(self.device)
        self.generator=torch.Generator(device=self.device).manual_seed(self.seed)
        self.ranks=[]

    def refresh(self,q):
        self.order=ordering(self.cells,self.p,q,self.method).to(self.device)
        return self.order

    def locate(self,u,cdf,record):
        # The first reset uses the unchanged common sampler. Each subsequent
        # call has exactly the lanes just reset by one simulator step.
        n=len(u)
        assert n>0 and u.ndim==1 and u.dtype==torch.float64
        ranks=torch.randperm(n,generator=self.generator,device=self.device,dtype=torch.int64)
        if record:
            self.ranks.append(ranks.int())
        z=((u+ranks)/n).clamp_max(1.-2.**-53)
        return self.order[torch.searchsorted(cdf,z,right=True)]

    def data(self):
        ranks=torch.cat(self.ranks).cpu() if self.ranks else torch.empty(0,dtype=torch.int32)
        return dict(shuffle=self.seed,ranks=ranks)


def reconstruct(method,summary,starts,n,u):
    """Rebuild reset groups in ticket order from episode lengths and terminal times."""
    assert method in STRATIFIED and (starts[:n]==0).all() and (starts[n:]>0).all()
    assert (np.diff(starts)>=0).all() and u.dtype==np.float64
    assert summary['shuffle']==summary['seed']+SHUFFLE
    ranks=summary['ranks'].numpy()
    assert ranks.dtype==np.int32 and ranks.shape==(len(starts)-n,)
    counts=np.bincount(starts[n:])
    assert counts.max(initial=0)<=n
    sizes=counts[starts[n:]]
    assert ((ranks>=0)&(ranks<sizes)).all()
    global_index=(counts.cumsum()-counts)[starts[n:]]+ranks
    assert (np.bincount(global_index,minlength=len(ranks))==1).all()
    z=u.copy()
    z[n:]=np.minimum((u[n:]+ranks)/sizes,np.nextafter(1.,0.))
    return z


def replay_order(method,cells,p,q):
    s=np.arange(len(cells))
    key=cells//5 if method=='strata' else q/p
    return np.lexsort((s,key,cells%5))


def verify_last_task(starts,tasks,share):
    """For each simultaneous reset, the last task covers a suffix of the CDF."""
    assert starts.ndim==1 and starts.shape==tasks.shape and 0.<share<1.
    assert starts.dtype.kind in 'iu' and (starts>0).all()
    assert tasks.dtype.kind in 'iu' and ((tasks>=0)&(tasks<5)).all()
    if not len(starts):
        return dict(batches=0,draws=0,actual=0,expected=0.,max_error=0.,iid_variance=0.,variance=0.)
    n=np.bincount(starts)
    hit=np.bincount(starts[tasks==4],minlength=len(n))
    target=n*share
    # The endpoint can round on the last few bits when share is a rational.
    assert (hit>=np.floor(target)).all() and (hit<=np.ceil(target)).all()
    fractional=target-np.floor(target)
    return dict(batches=int(np.count_nonzero(n)),draws=len(starts),actual=int(hit.sum()),
                expected=float(target.sum()),max_error=float(np.max(np.abs(hit-target))),
                iid_variance=float(len(starts)*share*(1.-share)),
                variance=float(fractional@(1.-fractional)))
