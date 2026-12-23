"""Restore the official five-task 54k state and switch entropy inside a continuous run."""
from pathlib import Path
import torch

from five_banks import OFFICIAL
from run_event import event
from state_risk import digest,load

PARENT_LR=5.0625003495952114e-05
OPEN={36:24,5000:4000}


def coefficient(updates,step):
    assert updates in OPEN and 1<=step<=updates
    return .006 if step<=OPEN[updates] else 0.


def equal_state(expected,actual):
    if isinstance(expected,dict):
        assert expected.keys()==actual.keys()
        for k,v in expected.items():
            equal_state(v,actual[k])
    elif isinstance(expected,(list,tuple)):
        assert len(expected)==len(actual)
        for v,w in zip(expected,actual,strict=True):
            equal_state(v,w)
    elif torch.is_tensor(expected):
        assert expected.dtype==actual.dtype and torch.equal(expected.cpu(),actual.detach().cpu())
    else:
        assert expected==actual


def initialize(runner,checkpoint,trial):
    path=Path(checkpoint)
    assert digest(path)==OFFICIAL and runner.current_learning_iteration==54001
    state=load(path)
    assert state['iter']==54000 and runner.is_distributed
    alg=runner.alg
    assert alg.entropy_coef==trial.entropy==.006 and alg.learning_rate==PARENT_LR
    for name,net in [('actor',alg.actor),('critic',alg.critic)]:
        source=state[name+'_state_dict']
        assert int(source['obs_normalizer.count'])==8650883072
        equal_state(source,net.state_dict())
    opt=state['optimizer_state_dict']
    assert [int(v['step']) for v in opt['state'].values()]==[1080020]*45
    equal_state(opt,alg.optimizer.state_dict())
    assert all(g['lr']==PARENT_LR for g in alg.optimizer.param_groups)
    seed=int(runner.env.unwrapped.cfg.seed)
    event('POOL_PARENT',seed,OFFICIAL,state['iter'],1080020,8650883072,PARENT_LR)
    alg.pool_update=0


def before_update(alg,trial,ticks):
    step=alg.pool_update+1
    assert ticks==32*step and alg.entropy_coef==coefficient(trial.updates,max(1,step-1))
    alg.entropy_coef=coefficient(trial.updates,step)
    alg.pool_update=step


def after_update(alg,trial,ticks,seed,target,cover):
    step=alg.pool_update
    assert step*32==ticks and coefficient(trial.updates,step)==alg.entropy_coef
    assert [g['lr'] for g in alg.optimizer.param_groups]==[alg.learning_rate]
    event('POOL_UPDATE',seed,step,alg.entropy_coef,alg.learning_rate)
    if step==1000 or (step==trial.updates==36):
        # Exclusive snapshots for a prospective *training* check on the first block.
        # Include resets at tick==ticks. They are excluded from complete-horizon cohorts.
        all_starts=target.draw.audit()
        assert ticks==cover.ticks==all_starts['tick']
        with (target.folder/f'first-block-{seed}.pt').open('xb') as out:
            torch.save(dict(seed=seed,ticks=ticks,bank=target.sha,draws=all_starts,
                            failures=torch.cat(cover.failed).detach().cpu()),out)
