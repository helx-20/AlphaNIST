"""One observed trajectory per start. Features stop strictly before the policy draw."""
from pathlib import Path
import math
import torch
from torch import nn
from sensitivity_read import WIDTH,law,read_index,verified,digest,PARTS

DIM=224
GAPS=('outcome','one','eight')
MODELS=tuple((gap,width) for gap in GAPS for width in (8,44))
SCALE=100.
FLOOR=1.e-5


def offsets(steps,n):
    steps=steps.long()
    start=steps.cumsum(0)-steps
    row=torch.arange(n,device=steps.device)
    lane=torch.repeat_interleave(torch.arange(len(steps),device=steps.device),steps,output_size=n)
    age=row-start[lane]
    left=steps[lane]-age
    return start,lane,age,left


def risk(before):
    return before[:,159:161].sum(1).clamp(0.,1.)


def features(before,age,task):
    """No current innovation, outcome, remaining length, eventual hazards or later observations."""
    n=len(age)
    assert before.shape==(n,161) and task.shape==(n,)
    x=before
    differences=[]
    for right,d in ((35,7),(65,6),(110,9),(150,8)):
        differences.append(x[:,right-d:right]-x[:,right-2*d:right-d])
    p=risk(x)
    a=age.to(x)
    t=a/350.
    ticks=torch.stack((t,t.square(),a.log1p(),a.clamp_max(8)/8.,a.clamp_max(32)/32.,
                       a.clamp_max(128)/128.,(350.-a).log(),(a==0).to(x)),1)
    task_flags=(task[:,None]==torch.arange(5,device=x.device)[None,:]).to(x)
    u=x[:,150:158]
    out=torch.cat((x,*differences,x[:,159:161].clamp_min(1.e-7).log(),p[:,None],
                   (1.-p).clamp_min(1.e-7).log()[:,None],task_flags,ticks,
                   u.tanh(),(-u.square()*.5).exp()),dim=1)
    assert out.shape==(n,DIM)
    return out


def standardized(before,age,task,stats):
    x=features(before,age,task)
    return ((x-stats[0])/stats[1]).clamp(-6.,6.).half()


def pairs(dev):
    return torch.triu_indices(8,8,offset=1,device=dev)


def basis(e,width,ij=None):
    """Gaussian orthonormal coordinates. The last 28 are lexicographic off-diagonals."""
    assert e.ndim==2 and e.shape[1]==8 and width in (8,44)
    if width==8:
        return e
    i,j=pairs(e.device) if ij is None else ij
    return torch.cat((e,(e.square()-1.)/math.sqrt(2.),e[:,i]*e[:,j]),dim=1)


def targets(pred,failed,left):
    """Success labels minus current success prediction, using failure probabilities internally."""
    assert len(pred)==len(failed)==len(left)>0 and pred.ndim==left.ndim==failed.ndim==1
    y=[pred-failed]
    j=torch.arange(len(pred),device=left.device)
    for k in (1,8):
        nxt=pred[torch.where(left>k,j+k,j)]
        y.append(pred-torch.where(left>k,nxt,failed))
    return torch.stack(y,1)


class Head(nn.Module):
    def __init__(self,width):
        super().__init__()
        assert width in (1,8,44)
        self.width=width
        dims=(DIM,192,128,64)
        layers=[]
        for a,b in zip(dims,dims[1:]):
            layers.extend([nn.Linear(a,b),nn.SiLU()])
        self.core=nn.Sequential(*layers,nn.Linear(64,width))
        nn.init.zeros_(self.core[-1].weight)
        nn.init.zeros_(self.core[-1].bias)

    def forward(self,x,p):
        out=self.core(x.float())
        if self.width==1:
            # Residual logit of the old, frozen safety + timeout probability.
            return out[:,0]+torch.logit(p,eps=FLOOR)
        # Fixed envelope for heteroscedasticity. Divide by SCALE outside training.
        return out*(p*(1.-p)+.0004).sqrt()[:,None]*10.


def objective(net,x,p,goal,ij=None):
    z=net(x,p)
    if net.width==1:
        return nn.functional.binary_cross_entropy_with_logits(z,goal)
    # Drop the constant phi^2 R^2 term of coefficient-space regression.
    phi=basis(goal[:,:8],net.width,ij)
    return (z*(z-2.*SCALE*goal[:,8:9]*phi)).sum(1).mean()


@torch.no_grad()
def predict(net,x,p):
    raw=torch.cat([net(u,v) for u,v in zip(x.split(32768),p.split(32768),strict=True)])
    return raw.sigmoid() if net.width==1 else raw/SCALE


def network(statedict,width,dev):
    model=Head(width)
    model.load_state_dict(statedict,strict=True)
    assert all(x.isfinite().all() for x in model.parameters())
    return model.to(dev).eval().requires_grad_(False)


def distributions(root,risk_path,dev):
    torch.set_num_threads(4)
    _,_,q=law(root,risk_path)
    cdf=q.cumsum(0)
    cdf[-1]=1.
    return cdf.to(dev)


def check_starts(cdf,seed,slots):
    assert cdf.device.type=='cuda' and cdf.dtype==torch.double
    g=torch.Generator(device=cdf.device).manual_seed(seed+2)
    r=torch.rand(65536,dtype=torch.float64,device=cdf.device,generator=g)
    expected=torch.searchsorted(cdf,r[:WIDTH],right=True)
    assert torch.equal(expected.cpu(),slots.long()),('slot replay failed',seed)


def from_shard(base,part,rec,dev,cdf):
    z=verified(base,part,rec['i'],rec['rank'],rec['raw'])
    check_starts(cdf,7700000+20*rec['i']+rec['rank'],z['slot'])
    data=z['data'].to(dev)
    assert len(data)==rec['rows']
    length=z['steps'].to(device=dev,dtype=torch.long)
    start,lane,age,left=offsets(length,len(data))
    task=z['task'].long().to(dev)
    failed=(z['label']>0).float().to(dev)
    return dict(data=data,length=length,start=start,lane=lane,age=age,left=left,
                task=task,fail=failed,weight=z['weight'].to(dev),code=z['label'].to(dev))


def batch_index(w,part):
    file=w/f'sensitivityIndex88{part.capitalize()}.json'
    return read_index(file,part),digest(file)


def checking(index,shas):
    """Reject split overlap by any of the fingerprints we can check across machines."""
    assert set(index)==set(shas) and len(set(shas.values()))==len(index)
    for name,out in index.items():
        assert name==out['part'] and out['tag']==PARTS[name][0]
    for k in ('raw','seed','initial','random','doc'):
        vals=[r[k] for part in index.values() for r in part['records']]
        assert len(vals)==len(set(vals)),k
