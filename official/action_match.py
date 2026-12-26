"""Eight-step physical replay diagnostic only. No episode labels, rewards, or policy changes."""
from hashlib import sha256
import os
from pathlib import Path
import sys
import torch

PIN='93b5aa36efb560f94b4f2ada69fb787663d7bb4bb51c25b9481b7c62f622cabc'
COLUMNS=('held','fixed','joints','vel','warm','policy','cloud')
PAIRS=('AB','AC','BC')


def dif(x):
    """[n,3,...] -> [n,3] row supremum in AB, AC, BC order."""
    a,b,c=x.flatten(2).unbind(1)
    return torch.stack([(i-j).abs().amax(1) for i,j in ((a,b),(a,c),(b,c))],1)


def snapshot(raw,copier,obs,ix):
    base=raw.scene.env_origins[ix]
    def xyz(name):
        return raw.scene[name].data.root_state_w.torch[ix][...,:3]-base
    joints=raw.scene['robot'].data
    fields=(xyz('held_asset'),xyz('fixed_asset'),joints.joint_pos.torch[ix],
            joints.joint_vel.torch[ix],copier.warm[ix],obs['policy'][ix],obs['perception'][ix])
    assert len(fields)==len(COLUMNS)
    return torch.stack([dif(x) for x in fields],-1)


def link(mu,sd,noise,ix,active,shared):
    """Use a common noise or literally reuse A's action. Release all at first end."""
    a,b,c=ix.T
    out=mu+sd*noise
    for dst in (b,c):
        same=torch.where(shared[:,None],mu[dst]+sd[dst]*noise[a],out[a])
        out[dst]=torch.where(active[:,None],same,out[dst])
    return out


@torch.no_grad()
def sample(runner,copier,head,i,rank,mode):
    from action_probe import begin,MirrorOrder,choose,triple,FIRST,CLOCK,CHECK
    from mirror_noise import snapshot as snap,replay
    assert mode=='middle' and FIRST==352 and CLOCK==tuple(range(352,416,8))
    env,alg=runner.env,runner.alg
    raw=env.unwrapped
    acc=copier.acc
    draw=acc.target_training.draw
    obs,order,_,_,entry=begin(env,copier,i,rank)
    rule=MirrorOrder(order,i,rank,8,source='new8')
    rng=torch.Generator(device=order.device).manual_seed(entry['seed']+23)
    err=order.new_zeros(())
    events=[]
    for k in range(416):
        if k in CHECK:
            w=draw.ratio[acc.sampled_slots.long()]
            p,s,z=choose(alg,obs,head,rule,k,raw.episode_length_buf.long(),w,mode,rng)
            if k in CLOCK:
                ix=triple(p)
                assert len(s)==len(ix)>0 and torch.equal(ix[:,0],s) and ix.unique().numel()==ix.numel()
                task=acc.sampled_cells[s].long()%5
                alive=torch.ones(len(ix),device=s.device,dtype=torch.bool)
                shared=torch.rand(len(ix),generator=rng,device=s.device)<.5
                copier.copy(p.source,p.destination,obs)
                frames=[snapshot(raw,copier,obs,ix)]
                assert (frames[0][:,:,4:]==0).all()
                mask=[alive]
                actions=[]
        if k<FIRST:
            act=alg.act(obs)
        else:
            state=snap(order.device)
            act=alg.act(obs)
            after=snap(order.device)
            tx=alg.transition
            mu,sd=tx.distribution_params
            eps=replay(mu,sd,act,state,after)
            act.copy_(link(mu,sd,eps,ix,alive,shared))
            assert (dif(act[ix])[alive & ~shared]==0).all()
            tx.actions_log_prob=alg.actor.get_output_log_prob(act).detach()
            assert torch.equal(after,snap(order.device))
            actions.append(torch.stack((dif(mu[ix]),dif(act[ix])),2))
        draw.tick=k+1
        obs,reward,ended,extras=env.step(act)
        err+=raw.termination_manager.get_term('solver_fault').long().sum()
        done=ended.flatten().bool()
        if k>=FIRST:
            alive=alive & ~done[ix].any(1)
            frames.append(snapshot(raw,copier,obs,ix))
            mask.append(alive)
            if k%8==7:
                events.append(dict(task=task,shared=shared,ix=ix,origins=raw.scene.env_origins[ix],
                    alive=torch.stack(mask,1),state=torch.stack(frames,1),actions=torch.stack(actions,1)))
        alg.process_env_step(obs,reward,ended,extras)
        copier.restore(done)
        if k%32==31:
            assert alg.storage.step==32
            alg.storage.clear()
    assert int(err)==0 and len(events)==8
    full={key:torch.cat([e[key] for e in events]).cpu() for key in events[0]}
    n=len(full['ix'])
    assert full['alive'].shape==(n,9) and full['state'].shape==(n,9,3,7)
    assert full['actions'].shape==(n,8,3,2)
    assert full['actions'].isfinite().all() and full['state'].isfinite().all()
    entry.update(mode=mode,n=n,solver=int(err),draws=draw.total)
    return entry,full


def material(src):
    assert sha256(src).hexdigest()==PIN
    code=src.decode()
    before="int((full['outcome']!=0).sum())"
    assert code.count(before)==1
    return compile(code.replace(before,"int(full['alive'][:,-1].sum())"),'frozen_drift.py','exec')


def measure(runner,trial):
    scope={'__name__':'frozen_drift'}
    exec(material(Path(__file__).with_name('action_probe.py').read_bytes()),scope)
    scope.update(sample=sample,MODES=('middle',))
    return scope['measure'](runner,trial)


if __name__=='__main__':
    fp=Path(os.environ['A'])/'train.py'
    body=fp.read_text()
    st='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    assert body.count(st)==1
    sys.argv[0]=str(fp)
    code=compile(body.replace(st,'    from action_match import measure\n    measure(self,trial)'),str(fp),'exec')
    exec(code,dict(__name__='__main__',__file__=str(fp)))
