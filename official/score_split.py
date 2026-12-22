"""Per-action fan chosen from a frozen safety score and fresh same-task room."""
from pathlib import Path
from typing import NamedTuple
import json
import torch

from state_risk import digest
from blend_starts import BLENDS
from task_capacity import CAPS,Room


SWEEP='9fe031f7149246b4fb5b360f0766848125a4a39eddd38d072a375b7620845dfc'
FAN=8
LIMIT=32


def rule(method):
    """The divisor can vary by task. Zero reserves all fresh lanes."""
    if method in CAPS:
        return list(CAPS[method]),True
    if method in BLENDS:
        return BLENDS[method][0],True
    if method not in ('score','quarter','mass','thin'):
        raise ValueError(method)
    return (4 if method in ('quarter','thin') else 2,method in ('mass','thin'))


def scales():
    p=Path(__file__).with_name('scoreSweep53.json')
    assert digest(p)==SWEEP
    table=json.loads(p.read_text())['chosen']
    assert table['factor']==.5 and len(table['scales'])==5
    return table['scales']


class Plan(NamedTuple):
    src:torch.Tensor
    fan:torch.Tensor
    owner:torch.Tensor
    dst:torch.Tensor
    fresh:torch.Tensor
    resets:torch.Tensor       # new slots drawn before thinning, per task
    required:torch.Tensor     # path-eligible extra copies per task before capacity
    granted:torch.Tensor      # actual extra copies per task
    request:torch.Tensor      # unconstrained fan per lane
    eligible:torch.Tensor     # path-limited fan per lane


def counts(tasks,n=5):
    return tasks.new_zeros(n).scatter_add_(0,tasks,torch.ones_like(tasks))


def take_sorted(tasks,limits,order):
    """Stable within-task filtering of an existing priority or random permutation."""
    key=tasks[order]
    p=key.argsort(stable=True)
    key=key[p]
    size=counts(key)
    base=size.cumsum(0)-size
    position=torch.arange(len(p),device=p.device)-base[key]
    return order[p[position<limits[key]]],size


def choose(task,age,path,score,gen,cut,ordinal,method='score',room=None):
    """Integer path products bound all leaves. Reset scores never enter the draw."""
    assert task.ndim==1 and task.shape==age.shape==path.shape==score.shape
    assert task.dtype==path.dtype==torch.long and cut.dtype==torch.float64
    assert cut.shape==(5,) and ordinal.shape==(FAN-1,)
    torch._assert_async(((task>=0)&(task<5)&(age>=0)&(age<350)&(score>=0)&(score<=1)
                         &(path>=1)&(path<=LIMIT)).all(),'bad score or lane state')
    fresh=torch.where(age==0)[0]
    resets=counts(task[fresh])
    divisor,damp=rule(method)
    adjusted=score.double()/path if damp else score.double()
    priority=adjusted[:,None]/(ordinal+.5)
    available=(age[:,None]>0)&(priority>=cut[task,None])
    eligible=available&(path[:,None]*(ordinal+1)<=LIMIT)
    step_request=available.sum(1)+1
    step_allowed=eligible.sum(1)+1
    # Row-major candidates guarantee lane then ordinal tie breaking.
    lane,j=torch.where(eligible)
    order=priority[lane,j].argsort(descending=True,stable=True)
    if method in CAPS:
        # A state caches its five divisors on the rollout device.
        if room is None:
            room=Room(method,task.device)
        assert room.method==method
        spaces=room(resets)
    else:
        spaces=resets//divisor
    sel,required=take_sorted(task[lane],spaces,order)
    granted=torch.minimum(required,spaces)
    # Strictly decreasing priorities on each eligible source imply prefix allocation.
    extra=counts(lane[sel],len(task))
    torch._assert_async((j[sel]<extra[lane[sel]]).all(),'non-prefix ticket')
    src=torch.where(extra>0)[0]
    src=src[task[src].argsort(stable=True)]
    fan=1+extra[src]
    owner=torch.arange(len(src),device=task.device).repeat_interleave(fan-1,output_size=len(sel))
    perm=torch.randperm(len(fresh),generator=gen,device=task.device)
    ix,_=take_sorted(task[fresh],granted,perm)
    dst=fresh[ix]
    assert len(dst)==len(sel)
    torch._assert_async(((task[dst]==task[src[owner]])&(age[dst]==0)&(age[src[owner]]>0)).all(),
                        'invalid copy destination')
    torch._assert_async(((fan>=2)&(fan<=step_allowed[src])&(path[src]*fan<=LIMIT)).all(),
                        'invalid branch count')
    return Plan(src,fan,owner,dst,fresh,resets,required,granted,step_request,step_allowed)


class State:
    def __init__(self,n,device,method='score'):
        self.method=method
        self.divisor,_=rule(method)
        self.room=Room(method,device) if method in CAPS else None
        self.cut=torch.tensor(scales(),device=device,dtype=torch.float64)
        self.ordinal=torch.arange(1,FAN,device=device)
        self.path=torch.ones(n,device=device,dtype=torch.long)
        self.base=torch.ones(n,device=device,dtype=torch.float32)

    def plan(self,task,age,score,gen):
        return choose(task,age,self.path,score,gen,self.cut,self.ordinal,self.method,self.room)

    def transfer(self,task,w,last,p):
        """Thin fresh starts by task independently of slot, then assign equal children."""
        d=self.path
        b=self.base
        src,dst=p.src,p.dst
        old=w[src].double()
        torch._assert_async(((d[p.fresh]==1)&(b[p.fresh]==1)&(w[p.fresh]==1)).all(),'stale reset')
        remaining=p.resets-p.granted
        origin=(p.resets.double()/remaining.clamp_min(1)).float()
        if self.room is None:
            torch._assert_async((p.granted*self.divisor<=p.resets).all(),'too few fresh starts')
        else:
            torch._assert_async((p.granted<=self.room(p.resets)).all(),'task capacity exceeded')
        b[p.fresh]=origin[task[p.fresh]]
        d[src]*=p.fan
        d[dst]=d[src][p.owner]
        b[dst]=b[src][p.owner]
        last[dst]=last[src][p.owner]
        w.copy_(b/d)
        torch._assert_async(((d>=1)&(d<=LIMIT)&(b>=1)&(b<=2)&(w>=1/LIMIT)&(w<=2)).all(),
                            'path or weight outside limits')
        torch._assert_async(((old-p.fan*w[src].double()).abs()<3e-7).all(),'parent mass changed')
        torch._assert_async((w[dst]==w[src][p.owner]).all(),'unequal children')

    def reset(self,done):
        self.path.masked_fill_(done,1)
        self.base.masked_fill_(done,1.)
