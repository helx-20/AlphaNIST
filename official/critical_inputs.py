"""Read inputs only, before any action or force. Verify against the phase recording in a separate process."""
SOURCE="01025c4a8bdd6c18f276e165774b281fb8a45b33ace4e4c24019deaf69b9d518"
from pathlib import Path
import os
from ease_replay import (EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,LANES,INIT,BLOCK,
                         STREAMS,program,digest,COLLECT,LIFT,MODEL,DESIGN,MOTION,GUARD,KEY,follow,LEVELS,
                         OBSERVER,panel,scheduled,coefficients)
EASE='5a89372ebd3cac0ab4905fb8492d7bde58269789fb6f77a531c2b33a76eabdda'
PLAN='cf47b4733554ebfb23f40d49be978842135f02c5b6c164b1380e59d86ebef7fa'
VIEW='fcf16b625600490a384cc89a3843e25fc3eb18d0df9c1e926c6b8e24d10ec5c9'


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and int(env.max_episode_length)==375 and seed==STREAMS[0]
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    phase=os.environ['MECH_PHASE']
    rows=[]
    root=bank.parents[2]
    model=root/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL and LEVELS==(1.,.9,.5,0.,1.)
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    kk=torch.arange(LANES,device=env.device)
    for j,(b,sig,seed,i,src) in enumerate(panel(root,phase)):
        draw=(121500 if phase=='pilot' else 121600)+j
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        for m in (0,):
            acc.state_data.copy_(state)
            acc.state_cell_indices.copy_(cells)
            slots=src.to(env.device)
            assert torch.equal(cells[slots]%5,torch.arange(LANES,device=env.device)//BLOCK)
            def force(*args,**kw):
                return reset(*args,state_ids=slots,**kw)
            acc._sampler.reset=force
            try:
                env.reset()
            finally:
                acc._sampler.reset=reset
            assert torch.equal(acc.sampled_slots,slots)
            assert torch.equal(acc.state_data[slots],state[slots])
            assert torch.equal(variant.variant_ids.long(),desired)
            assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            q=raw.scene['robot'].data.joint_pos.torch.clone()
            assert torch.equal(q,state[slots,13:22])
            mu=coefficients(raw)
            import hashlib
            from guard import limits,execute
            get=env.get_observations()
            exact=hashlib.sha256()
            for key in sorted(get.keys()):
                exact.update(get[key].cpu().contiguous().numpy().tobytes())
            cloud=get['perception'].reshape(LANES,768,3)[:,::16].flatten(1)
            x=torch.cat((get['policy'],cloud),1)
            assert x.shape==(LANES,294) and x.dtype==torch.float32 and torch.isfinite(x).all()
            actor(get,stochastic_output=True)
            loc=actor.output_mean
            scale=actor.output_std
            g=torch.Generator(device=env.device).manual_seed(draw)
            eps=torch.randn((375,LANES,8),device=env.device,generator=g)
            cmd=execute(loc+eps[0]*scale,limits(env.device,.9))
            rows.append(dict(bank=sig,block=seed,seed=seed+i,slots=src,draw=draw,friction=mu,x=x.cpu(),
                             initial=exact.hexdigest(),mu=loc.cpu().clone(),raw=cmd.cpu()))
            print('INPUT_BATCH',j,seed,i,draw,exact.hexdigest(),flush=True)
    assert len(rows)==scheduled(phase)
    d=dict(model=MODEL,case=SOURCE,collector=digest(Path(__file__)),phase=phase,rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='critical124'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    assert digest(BASE/'follow_replay.py')==OBSERVER
    assert digest(BASE/'ease_replay.py')==EASE and digest(BASE/'PHASE_PLAN_CN.md')==PLAN
    assert digest(BASE/'phase_view.py')==VIEW
    assert digest(BASE/'phase_probe.py')==SOURCE
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()
