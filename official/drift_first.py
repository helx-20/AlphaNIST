"""One-action interventions on the separate RJ45 diagnostic panel. No PPO or validation."""
import hashlib
import json
from pathlib import Path

import torch

from drift_plan import LANES
from drift_source import bindings
from fork_panel import FLAGS
from guard import execute,limits
from state_risk import digest,load


SEED=1530490
PLANS={53000:'a910e4162ceae75713722cb6067a49eb2c6833ab3de1693ce1adc4261d3fd77c',
       54000:'180416ad249773cb9411e795c52eaee81509aff8a4f845cdb3e7cedb0e5cab7d'}
CAUSES=('abnormal','assembly_contact_force','oob')
assert FLAGS[1:4]==CAUSES


def plan(root):
    focus=set()
    panels=set()
    models={}
    for it,h in PLANS.items():
        path=Path(f'driftStarts{it}.json')
        assert digest(path)==h
        result=json.loads(path.read_text())
        cfg,actor,panel,_,_=bindings(root,it)
        panels.add(panel)
        models[it]=actor
        assert result['policy']==cfg['sha'] and result['it']==it
        r=result['tasks']['rj45']
        assert sum(z['first'] for z in r['first_slots'])==r['first']['events']
        focus.update(z['slot'] for z in r['first_slots'])
    panel,=panels
    bank=load(panel)['bank']
    assert bank['info']['tasks'][4]=='rj45' and bank['info']['tags'][2]=='start_near_assembled'
    ids=torch.where(bank['cells']==14)[0]
    assert len(focus)==12 and len(ids)==174 and focus.issubset(ids.tolist())
    return torch.tensor(sorted(focus)),ids,models,digest(panel)


def groups(focus,ids):
    g=torch.Generator().manual_seed(SEED)
    rest=ids[~torch.isin(ids,focus)]
    order=rest[torch.randperm(len(rest),generator=g)]
    repeats=LANES-128*len(focus)
    assert len(rest)==162 and repeats==1024 and len(ids.unique())==174
    slots=torch.cat([focus.repeat_interleave(128),order.repeat(7)[:repeats]])
    return slots[torch.randperm(LANES,generator=g)]


def conditions(actions,bound):
    """Use every condition. The gripper's binary action closes strictly below zero."""
    assert bound.shape==(7,) and (bound>0).all() and set(actions)=={53000,54000}
    result={}
    for it,a in actions.items():
        assert a.ndim==2 and a.shape[1]==8 and torch.isfinite(a).all()
        key=str(it)
        result[key]=a
        result[key+'_cap']=execute(a,bound)
        zero=a.clone()
        zero[:,:7]=0.
        result['hold_grip_'+key]=zero
        for suffix,value in [('open',0.),('closed',-1.)]:
            fixed=a.clone()
            fixed[:,7]=value
            result[key+'_'+suffix]=fixed
    result['zero_open']=torch.zeros_like(actions[53000])
    result['zero_closed']=result['zero_open'].clone()
    result['zero_closed'][:,7]=-1.
    result['repeat_53000']=actions[53000].clone()
    assert len(result)==13
    return result


def fingerprint(values):
    h=hashlib.sha256()
    for k in sorted(values.keys()):
        v=values[k].contiguous().cpu()
        assert torch.isfinite(v).all()
        h.update(k.encode()+str(v.dtype).encode()+str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def reset(clone,slots):
    acc=clone.acc
    clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
    acc.sampled_slots.fill_(-1)
    old=acc._sampler.reset
    acc._sampler.reset=lambda **kw: old(state_ids=slots,**kw)
    try:
        torch.manual_seed(SEED+1)
        obs,_=clone.env.reset()
    finally:
        acc._sampler.reset=old
    assert torch.equal(acc.sampled_slots,slots) and (acc.sampled_cells==14).all()
    assert (clone.raw.episode_length_buf==0).all()
    assert torch.equal(clone.mu,clone.orig_mu) and torch.equal(clone.friction,clone.orig_friction)
    return obs


@torch.inference_mode()
def run(root,clone,actor,step,cool):
    folder=root/'balanced20'/'drift53000'
    target=folder/'first.pt'
    assert not target.exists()
    focus,ids,models,panel=plan(root)
    env,raw=clone.env,clone.raw
    slots=groups(focus,ids).to(env.device)
    obs=reset(clone,slots)
    arm=raw.scene['robot'].actuators['panda_arm']
    term=raw.action_manager.get_term('arm_action')
    bound=arm.actuator_velocity_limit*arm.damping/(arm.stiffness*term._scale)*.9
    torch.testing.assert_close(bound,limits(env.device,.9).expand_as(bound))
    bound=bound[0].clone()
    actions={}
    parameters={}
    for it,path in models.items():
        params=load(path)['actor_state_dict']
        actor.load_state_dict(params,strict=True)
        torch.manual_seed(SEED+2)
        actions[it]=actor(obs,stochastic_output=True).clone()
        parameters[it]=dict(mean=actor.output_mean.clone().cpu(),sd=actor.output_std.clone().cpu())
        assert all(torch.equal(v.cpu(),params[k]) for k,v in actor.state_dict().items())
    cases=conditions(actions,bound)
    def signature(obs):
        return dict(obs=fingerprint(obs),state=fingerprint({'state':clone.state(clone.lanes)}),
                    material=fingerprint({'mu':clone.mu,'friction':clone.friction}))
    base=signature(obs)
    warm=clone.warm.clone()
    cfg=raw.termination_manager.get_term_cfg('assembly_contact_force')
    normal=cfg.func
    threshold=cfg.params['threshold']
    assert threshold==50.
    forces=[]
    def record(current,**kw):
        sensor=current.scene.sensors[kw['sensor_cfg'].name].data.force_matrix_w.torch
        force=sensor.norm(dim=-1).flatten(1).amax(1)
        out=normal(current,**kw)
        assert torch.equal(out,force>threshold)
        forces.append(force.clone().cpu())
        return out
    rows={}
    for key,command in cases.items():
        cool()
        obs=reset(clone,slots)
        clone.warm.copy_(warm)
        sig=signature(obs)
        assert sig==base,(key,sig,base)
        cfg.func=record
        try:
            _,_,flags=step(env,command.clone())
        finally:
            cfg.func=normal
        force,=forces
        forces.clear()
        assert torch.equal(flags[:,2].cpu(),force>threshold) and torch.isfinite(force).all()
        rows[key]=dict(signature=sig,actions=command.cpu(),flags=flags.cpu(),force=force)
        print('FIRST_CASE',key,len(rows),flush=True)
    with target.open('xb') as f:
        torch.save(dict(seed=SEED,slots=slots.cpu(),focus=focus,bound=bound.cpu(),threshold=threshold,
                        flags=list(FLAGS),panel=panel,models={i:digest(p) for i,p in models.items()},
                        plans=PLANS,base=base,policy=parameters,rows=rows),f)
    print('FIRST_COMPLETE',len(rows),len(focus),flush=True)
