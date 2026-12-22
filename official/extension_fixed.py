"""Apply each policy to the same archived inputs to separate means and exploration."""
from pathlib import Path
import json
import sys

import torch
from tensordict import TensorDict

from action_tail import bernoulli, observed
from actor_audit import inference, network
from drift_plan import CLOCK, COUNT, ROUNDS, WARM
from drift_report import check_stream
from drift_source import LOCK, bindings
from extension_curve import models
from extension_source import selected
from five import TASKS
from guard import limits
from state_risk import digest, load


SOURCE='e805a85a1ff3e9340c465f400388c0c93d514ba8ba14437ad525547f5151c515'


def sample(root):
    """Exactly 20 uniform, positive-age frames per task and inspection time."""
    path=root/'balanced20/drift53000/sources.pt'
    assert digest(path)==SOURCE
    cfg,_,panel,_,_=bindings(root,53000)
    rec=load(path)
    assert cfg==rec['cfg'] and cfg['rules'][0]=='uniform'
    starts,slots,age,_=check_stream(rec,load(panel)['bank']['cells'].long())
    tickets=rec['tickets'].long()
    keep=tickets[:,0]==0
    _,window,task,lane=tickets[keep,:4].T
    assert torch.equal(torch.bincount(window*5+task),torch.full((5*ROUNDS,),COUNT))
    n=len(task)
    assert len(torch.unique(window*cfg['n']+lane))==n==9600
    assert len(starts[keep].unique())==7979 and len(slots[keep].unique())==4512
    obs=TensorDict({k:rec['states']['obs_'+k][keep] for k in ('policy','perception')},batch_size=[n])
    assert obs['policy'].shape==(n,150) and obs['perception'].shape==(n,2304)
    desc=dict(sources=SOURCE,frames=n,starts=len(starts[keep].unique()),slots=len(slots[keep].unique()),
              age_range=[int(f(age[keep])) for f in (torch.min,torch.max)],
              first_tick=WARM,last_tick=WARM+CLOCK*(ROUNDS-1),period=CLOCK,per_task_time=COUNT)
    return obs,task,desc


def compare(base,current,cap,task):
    """Two one-factor substitutions and their interaction, in probability units."""
    x,a=base
    y,b=current
    assert x.shape==y.shape==(len(task),8) and a.shape==b.shape==(8,) and cap.shape==(7,)
    assert all(torch.isfinite(t).all() for t in (x,y,a,b,cap)) and min(a.min(),b.min(),cap.min())>0
    assert task.dtype==torch.long and torch.equal(torch.bincount(task),torch.full((5,),len(task)//5)) and len(task)>0
    def p(m,s):
        return bernoulli(m[:,:7],s[:7],cap)[:,-1]
    rates=dict(start=p(x,a),new_mean=p(y,a),new_sd=p(x,b),both=p(y,b),
               mean_only=observed(y[:,:7],cap)[:,-1].double())
    def group(mask):
        u={k:float(t[mask].mean()) for k,t in rates.items()}
        assert all(0<=v<=1 for v in u.values())
        interaction=u['both']-u['new_mean']-u['new_sd']+u['start']
        # Average each factor's change over both orders of substitution.
        mean=u['new_mean']-u['start']+.5*interaction
        sd=u['new_sd']-u['start']+.5*interaction
        assert abs(mean+sd-(u['both']-u['start']))<1.e-12
        return dict(n=int(mask.sum()),**u,interaction=interaction,mean_change=mean,sd_change=sd)
    all_rows=group(task>=0)
    by_task={name:group(task==j) for j,name in enumerate(TASKS)}
    for key in rates:
        assert abs(all_rows[key]-sum(z[key] for z in by_task.values())/5)<1.e-12
    return dict(macro=all_rows,tasks=by_task)


def run(root,training_file):
    training=json.loads(training_file.read_text())
    assert training['lock']==LOCK
    screen=selected(root/'target20',LOCK)
    paths,meta=models(screen,training,6)
    obs,task,panel=sample(root)
    model=network(obs)
    cap=limits('cpu',.9).double()
    rows={}
    for key,(_,path) in paths.items():
        state=load(path)
        assert digest(path)==meta[key]['sha']
        out=inference(model,obs,state['actor_state_dict'])
        assert out[1].tolist()==meta[key]['std']
        if key=='start':
            ref=out
        rows[key]=dict(sha=meta[key]['sha'],**compare(ref,out,cap,task))
    return dict(panel=panel,training=digest(training_file),lock=LOCK,limits=cap.tolist(),models=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(4700)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
