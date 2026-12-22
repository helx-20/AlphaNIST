"""Frozen follow-through after one controlled first command. No training or ranking."""
from pathlib import Path

import torch

from drift_first import FLAGS,SEED,fingerprint,groups,plan,reset
from drift_first_report import audit as audit_first
from drift_plan import HORIZON,LANES
from state_risk import digest,load

SOURCE='2bc237b8dd164ac06bb484dca35c4bff001ec9a8b83f2d991c92d903f9df18b5'
ORDER=('53000','hold_grip_53000','54000','hold_grip_54000')


def first_terminal(flags):
    """Only the first episode on each lane. Keep every simultaneous terminal flag."""
    assert flags.ndim==3 and flags.dtype==torch.bool and flags.shape[2]==len(FLAGS)
    assert not flags[:,:,0].any()
    ended=flags.any(2)
    assert ended.any(0).all()
    tick=ended.int().argmax(0)
    return tick+1,flags[tick,torch.arange(len(tick))]


@torch.inference_mode()
def run(root,clone,actor,step,cool):
    folder=root/'balanced20'/'drift53000'
    saved=folder/'first.pt'
    target=folder/'follow.pt'
    assert digest(saved)==SOURCE and not target.exists()
    d=load(saved)
    focus,ids,models,panel=plan(root)
    assert panel==d['panel'] and d['models']=={it:digest(path) for it,path in models.items()}
    audit_first(d,focus,ids)
    env,raw=clone.env,clone.raw
    assert HORIZON==350 and env.num_envs==LANES and env.clip_actions is None
    dev=torch.device(env.device)
    assert dev.type=='cuda' and torch.cuda.current_device()==0 and dev.index in (None,0)
    slots=groups(focus,ids).to(dev)
    reset(clone,slots)
    warm=clone.warm.clone()
    results={}
    reference=None
    for key in ORDER:
        cool()
        it=int(key[-5:])
        params=load(models[it])['actor_state_dict']
        actor.load_state_dict(params,strict=True)
        obs=reset(clone,slots)
        clone.warm.copy_(warm)
        signature=dict(obs=fingerprint(obs),state=fingerprint({'state':clone.state(clone.lanes)}),
                       material=fingerprint({'mu':clone.mu,'friction':clone.friction}))
        assert signature==d['base']
        alive=torch.ones(LANES,dtype=torch.bool,device=dev)
        observed=[]
        noise=[]
        for j in range(HORIZON):
            torch._assert_async((~alive|((raw.episode_length_buf==j)&(clone.acc.sampled_slots==slots))).all(),
                                'unclosed path changed age or slot')
            # The learner draws its normal action from its own per-tick stream,
            # independent of the number of completed or reset lanes.
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.manual_seed(SEED+2+j)
                action=actor(obs,stochastic_output=True).clone()
            noise.append(((action-actor.output_mean)/actor.output_std).clone())
            if j==0:
                assert torch.equal(action.cpu(),d['rows'][str(it)]['actions'])
                if key.startswith('hold'):
                    action[:,:7]=0.
                assert torch.equal(action.cpu(),d['rows'][key]['actions'])
                first=action.cpu()
            obs,done,flags=step(env,action)
            observed.append(flags.clone())
            alive&=~done
            clone.restore(done)
            if (j+1)%100==0:
                print('FOLLOW_TICK',key,j+1,int(alive.sum()),flush=True)
        assert not alive.any() and all(torch.equal(v.cpu(),params[k]) for k,v in actor.state_dict().items())
        errors=torch.stack(noise).cpu()
        assert torch.isfinite(errors).all()
        if reference is None:
            reference=errors
        torch.testing.assert_close(errors,reference,atol=2.e-5,rtol=1.e-5)
        tape=torch.stack(observed).cpu()
        length,f=first_terminal(tape)
        results[key]=dict(signature=signature,action=first,flags=tape,noise=errors)
        print('FOLLOW_CASE',key,len(results),int((length==1).sum()),int(f[:,4].sum()),flush=True)
    with target.open('xb') as out:
        torch.save(dict(source=SOURCE,seed=SEED,horizon=HORIZON,models=d['models'],slots=slots.cpu(),
                        panel=panel,warm=fingerprint({'warm':warm}),rows=results),out)
    print('FOLLOW_COMPLETE',len(results),HORIZON,flush=True)
