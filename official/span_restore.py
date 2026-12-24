"""Keep the official adaptive PPO implementation. Change only its final entropy coefficient."""
import math
import torch

from run_event import event
from state_risk import digest,load

PARENT='c8530aaad2414acd088af53db8ab15f0c434920bdb91d55c9af855512d49fbc3'
SOURCE='009983838643c1a6ce166b21f5cd490dc16b9459c5603d43ab28f4c1416d6865'
START_LR=5.0625003495952114e-5
OPEN={36:24,10000:9000}
SEEDS=(70,71)
BASE=59000
SIM='2b21af59b17d7dd645db68b61eb457d396cfbf9f'


def stem(n):
    assert n in OPEN
    return f'AdaptiveLongS70U{n}'


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,x in a.items():
            equal(x,b[k])
    elif isinstance(a,(tuple,list)):
        assert isinstance(b,type(a)) and len(a)==len(b)
        for x,y in zip(a,b,strict=True):
            equal(x,y)
    elif torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype==b.dtype and torch.isfinite(a).all()
        assert torch.equal(a.detach().cpu(),b.detach().cpu())
    else:
        assert a==b


def source(path):
    assert path.name=='model_59000.pt' and digest(path)==PARENT
    st=load(path)
    assert st['iter']==BASE
    for k in ('actor','critic'):
        assert int(st[k+'_state_dict']['obs_normalizer.count'])==9961603072
    opt=st['optimizer_state_dict']
    assert [int(v['step']) for v in opt['state'].values()]==[1180020]*45
    assert [g['lr'] for g in opt['param_groups']]==[START_LR]
    return st


def report(path,sheet):
    import json
    from light_report import checkpoint
    assert digest(sheet)==SOURCE
    assert digest(path.parent/'params'/'agent.yaml')=='b1258d34680b2ded2db36c08fda7e53fb9c5209e1c6931a844858cb3c2552e2d'
    assert digest(path.parent/'params'/'env.yaml')=='ba27a463fe02494df3ea9b8532ed0a2c43c1a230acecaef5c8816856ba563030'
    d=json.loads(sheet.read_bytes())
    assert d['seeds']==[68,69] and d['stem']=='AdaptiveS68U5000' and d['solver_faults']==0
    assert d['trace'][-1]==dict(updates=6000,**checkpoint(path,6000,.006))
    assert d['trace'][-1]['sha']==PARENT
    state=source(path)
    for k in ('actor_state_dict','critic_state_dict','optimizer_state_dict'):
        equal(state[k],state[k])
    return d['trace'][-1]


def bind(runner,path):
    st=source(path)
    a=runner.alg
    assert runner.current_learning_iteration==BASE+1 and runner.is_distributed
    for k in ('actor','critic'):
        equal(st[k+'_state_dict'],getattr(a,k).state_dict())
    equal(st['optimizer_state_dict'],a.optimizer.state_dict())
    assert a.learning_rate==START_LR and a.entropy_coef==.006
    event('LONG_PARENT',int(runner.env.unwrapped.cfg.seed),PARENT,BASE,1180020,9961603072,START_LR)


def entropy(n,i):
    assert n in OPEN and 1<=i<=n
    return .006 if i<=OPEN[n] else 0.


def schedule(alg,n,seed):
    assert n in OPEN and seed in SEEDS
    native=alg.update
    used=0
    def update():
        nonlocal used
        assert alg.entropy_coef==entropy(n,max(used,1))
        used+=1
        alg.entropy_coef=entropy(n,used)
        before=alg.learning_rate
        assert [g['lr'] for g in alg.optimizer.param_groups]==[before]
        result=native()
        after=alg.learning_rate
        assert alg.entropy_coef==entropy(n,used)
        assert math.isfinite(after) and 9.9999997e-6<=after<=.010001
        assert [g['lr'] for g in alg.optimizer.param_groups]==[after]
        event('LONG_STEP',seed,used,alg.entropy_coef,before,after)
        return result
    def complete():
        assert used==n and alg.entropy_coef==0.
        event('LONG_DONE',seed,used)
    alg.update=update
    return complete
