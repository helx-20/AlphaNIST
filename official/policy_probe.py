"""Build frozen policy diagnostics. Only the actor is exported, never an optimizer."""
import json
from pathlib import Path
import sys

import torch

from joint_compare import verified
from light_report import checkpoint
from refresh_training import NAMES
from state_risk import digest,load
from wrist_replay import BANK


ARMS=('plain','fixed')
YEARS=(55,56,57,58,59)
# The existing full-cap replays at 55/55 and 59/59 are the two unmodified controls.
RECIPES={'early':(55,59),'p56':(56,59),'middle':(57,59),'p58':(58,59),'average':(None,59),'late':(59,55)}
STD='distribution.std_param'
MEAN='obs_normalizer._mean'
VAR='obs_normalizer._var'
DEV='obs_normalizer._std'
COUNT='obs_normalizer.count'


def label(arm,case):
    assert arm in ARMS and case in RECIPES
    return f'probe_{arm}_{case}'


def identical(a,b):
    """Match the stored representation, including signed zero."""
    return (a.dtype==b.dtype and a.shape==b.shape and
            torch.equal(a.reshape(-1).contiguous().view(torch.uint8),
                        b.reshape(-1).contiguous().view(torch.uint8)))


def parameters(states,case):
    assert tuple(states)==YEARS and case in RECIPES
    epoch,scale=RECIPES[case]
    sample=states[57]
    assert all(k in sample for k in (STD,MEAN,VAR,DEV,COUNT))
    for row in states.values():
        assert set(row)==set(sample) and (row[STD]>0).all() and row[STD].shape==(8,)
        assert row[COUNT].dtype==torch.int64 and row[COUNT].ndim==0
        assert row[VAR].shape==row[MEAN].shape==row[DEV].shape and (row[VAR]>=0).all()
        torch.testing.assert_close(row[DEV],row[VAR].sqrt())
        for k,v in row.items():
            assert v.shape==sample[k].shape and v.dtype==sample[k].dtype
            assert torch.isfinite(v).all() and (v.is_floating_point() or k==COUNT)
    if epoch is not None:
        result={k:v.clone() for k,v in states[epoch].items()}
    else:
        def stack(k):
            return torch.stack([states[t][k].double() for t in YEARS])
        # Equal weights on actors. Combine observation moments using total variance.
        # These running statistics overlap in time and are never treated as disjoint data.
        means=stack(MEAN)
        mean=means.mean(0)
        var=(stack(VAR)+(means-mean).square()).mean(0)
        count=stack(COUNT).mean(0)
        assert count.item()==int(sample[COUNT])
        result={MEAN:mean.to(sample[MEAN]),VAR:var.to(sample[VAR]),COUNT:sample[COUNT].clone()}
        result[DEV]=result[VAR].sqrt()
        for k,v in sample.items():
            if k not in result and k!=STD:
                result[k]=stack(k).mean(0).to(v)
    result[STD]=states[scale][STD].clone()
    assert set(result)==set(sample)
    if epoch is not None:
        assert all(identical(v,states[epoch][k]) for k,v in result.items() if k!=STD)
    assert identical(result[STD],states[scale][STD])
    assert all(torch.isfinite(v).all() for v in result.values())
    return result


def originals(arm):
    assert arm in ARMS
    stem=NAMES[arm]
    origin=Path(stem+'.json')
    log=origin.with_suffix('.log')
    data=json.loads(origin.read_bytes())
    assert data['stem']==stem and data['log']==digest(log)
    assert data['updates']==5000 and data['entropy']==data['solver_faults']==0
    actors={}
    stamps={}
    for at in YEARS:
        it=at*1000
        model=verified(log,it,offset=1000)
        row,=[x for x in data['trace'] if x['updates']==it-53000]
        cfg=checkpoint(model,it-53000,0.)
        assert cfg['sha']==row['sha']
        stamps[str(at)]=cfg['sha']
        actors[at]=load(model)['actor_state_dict']
    assert len(set(stamps.values()))==5
    return actors,dict(training=digest(origin),log=digest(log),checkpoints=stamps)


def package(root,arm,case,save=False):
    key=label(arm,case)
    states,proof=originals(arm)
    x=parameters(states,case)
    dest=root/'policyProbe56'/(key+'.pt')
    output=root/'jointReplay56'/key/'full'
    bank=root/'fiveBanks'/'8741'/'bank.pt'
    assert digest(bank)==BANK
    plan=dict(arm=arm,case=case,inputs=proof,mean=RECIPES[case][0],scale=RECIPES[case][1])
    if save:
        assert not output.exists()
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('xb') as f:
            torch.save(dict(actor_state_dict=x,diagnostic=plan),f)
    saved=load(dest)
    assert set(saved)=={'actor_state_dict','diagnostic'} and saved['diagnostic']==plan
    assert set(saved['actor_state_dict'])==set(x)
    for k,v in saved['actor_state_dict'].items():
        assert identical(v,x[k])
    return dest,digest(dest),bank,output,key,plan


if __name__=='__main__':
    _,root,arm,case,mode=sys.argv
    assert mode in ('save','check')
    torch.set_num_threads(2)
    p,sha,bank,out,key,plan=package(Path(root),arm,case,save=mode=='save')
    print(p,sha,bank,out,key)
