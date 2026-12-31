"""A fixed first command per trial. Neither the actor nor the official task is edited."""
from pathlib import Path
import inspect
import os
import re
import hashlib
from reset_probe import (OBSERVER, EASE, CONTROL, PIN, BASE, BANK, LANES, INIT, BLOCK, STREAMS, MODEL, DESIGN,
                         digest, source, scheduled, coefficients, probe, KEYS, COLS, INITIAL, AUX)
from gap_replay import PINS, ENGINE, PIPELINE, pair, code_for, parameters, ahead, COUNTER

PROVENANCE = {**PINS, 'gap_replay.py':'dafb12fc6e6c0c7176a40da6ac7754b23139e11f89b888468474268acfae2397',
              'reset_probe.py':'8444d30e93d154e20ed2806f09d644dc9661d24538e52c98338cd10433c549ac', 'ease_replay.py':EASE, 'follow_replay.py':OBSERVER,
              'phase_view.py':'fcf16b625600490a384cc89a3843e25fc3eb18d0df9c1e926c6b8e24d10ec5c9',
              'RAPID_PLAN_CN.md':'62bf11f9ce92b8d4f5a006888504ede33eca68b6f2f92e5dccaec3633d061c9b'}
ARMS = ('a','b','c','d','e')
REPEATS = ('1','2')


def specs(arm):
    assert arm in ARMS
    if arm=='e':
        return 1, .00125, .00125
    n,every=parameters(arm)
    assert n==8
    return every, .00125*(every or n), ahead(arm)


def configure(cfg,arm):
    from dt_counter import install
    physics=cfg.sim.physics
    assert (cfg.sim.dt,cfg.decimation)==(.01,4)
    assert (physics.num_substeps,physics.collision_decimation)==(8,0)
    assert not physics.deterministic and physics.deterministic_mode=='not_guaranteed'
    solver=physics.solver_cfg
    assert not solver.use_mujoco_cpu and not solver.use_mujoco_contacts and not solver.disable_sensors
    assert (solver.nconmax,solver.njmax)==(256,1024)
    assert physics.collision_cfg.rigid_contact_max==5000000
    every,period,forecast=specs(arm)
    physics.collision_decimation=every
    assert physics.collision_cfg.speculative_contact_gap_max==.01
    if arm=='e':
        # Use the native dt of one substep, verified on every collision call.
        assert period==forecast==.00125
        cls=solver.class_type
    else:
        cls=pair(solver.class_type,period,forecast)
    install(cls,8,period)


def args(out):
    m=re.fullmatch(r'(pilot|formal)([a-e])([12])([a-z])\.pt',out.name)
    assert m and out.parent.name=='case120rapid'
    phase,arm,rep,letter=m.groups()
    assert phase=='formal' or (arm in 'ae' and rep=='1')
    return phase,arm,rep,letter


def run(self,torch,TASKS,bank,output,seed):
    import numpy as np
    from phase_view import Meter
    phase,arm,rep,letter=args(output)
    every,period,forecast=specs(arm)
    calls=[32//(every or 8),32,0,0]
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
    core=raw.sim.backend_manager.backend
    assert (core.num_substeps,core.cfg.collision_decimation,core.dt,core.solver_dt)==(8,every,.01,.00125)
    assert raw.step_dt==.04 and not core.collision_pipeline.deterministic
    assert core.collision_pipeline.narrow_phase.global_contact_reducer.capacity==90000000
    paths=[Path(inspect.getfile(type(x))) for x in (core,core.solver_ops,core.cfg,core.solver)]
    assert {p.name:digest(p) for p in paths}==ENGINE
    assert digest(Path(inspect.getfile(type(core.collision_pipeline))))==PIPELINE
    if arm!='e':
        assert core.solver_ops._gap_route._pair==(period,forecast)
    clock=core.solver_ops._clock_counts
    robot=raw.scene['robot']
    print('RAPID_ROUTE',arm,rep,every,period,forecast,PIPELINE,flush=True)
    for j,(b,sig,seed,i,src,commands,ref) in enumerate(source(root,phase)):
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        slots=src.to(env.device)
        assert torch.equal(cells[slots]%5,torch.arange(LANES,device=env.device)//BLOCK)
        def force(*args,**kw):
            return reset(*args,state_ids=slots,**kw)
        def place():
            acc.state_data.copy_(state)
            acc.state_cell_indices.copy_(cells)
            acc._sampler.reset=force
            try:
                env.reset()
            finally:
                acc._sampler.reset=reset
            assert torch.equal(acc.sampled_slots,slots) and torch.equal(acc.state_data[slots],state[slots])
            assert torch.equal(variant.variant_ids.long(),desired)
            assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            assert torch.equal(robot.data.joint_pos.torch,state[slots,13:22])
        torch.manual_seed(71160+j)
        place()
        if j==0:
            meter=Meter(raw)
        assert hashlib.sha256(coefficients(raw).numpy().tobytes()).hexdigest()==PIN
        meter.start()
        before=clock.numpy().copy()
        v=probe(env,raw,torch,seed,commands.to(env.device))
        meter.end()
        delta=clock.numpy().copy()-before
        assert np.array_equal(delta,calls),delta
        assert len(meter.ns)==len(meter.samples)==1 and meter.ns.pop().item()==32
        samples=meter.samples.pop().cpu().contiguous()
        assert samples.shape==(LANES,32) and samples.isfinite().all() and (samples>=0).all()
        assert torch.allclose(samples[:,-1],v['post'][:,7],atol=.002,rtol=2.e-5)
        assert torch.equal(samples[:,-1]>50,v['y'][:,2])
        print('RAPID_BATCH',j,seed,i,int(v['y'][:,2].sum()),int((samples>50).any(1).sum()),flush=True)
        rows.append(dict(j=j,bank=sig,base=seed,seed=seed+i,slots=src,row=v,samples=samples,calls=delta.tolist()))
    assert len(rows)==scheduled(phase)
    data=dict(model=MODEL,source=ref,design=DESIGN,collector=digest(Path(__file__)),geom=PIN,
              phase=phase,arm=arm,rep=rep,ver=letter,engine=ENGINE,files=PROVENANCE,pipeline=PIPELINE,
              setup=meter.meta,period=period,forecast=forecast,flags=list(KEYS),cols=list(COLS),rows=rows)
    print('DT_VERIFIED',arm,rep,len(rows),*calls,flush=True)
    with output.open('xb') as f:
        torch.save(data,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    output=Path(os.environ['RESULT'])
    phase,arm,_,_=args(output)
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert output.parent.parent==bank.parents[2] and not output.exists() and phase==os.environ['MECH_PHASE']
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    assert all(digest(BASE/k)==v for k,v in PROVENANCE.items())
    file=BASE/'evaluate.py'
    exec(compile(code_for(file.read_text()),str(file),'exec'),
         dict(__name__='__main__',__file__=str(file),run=run,arm=arm,configure_clock=configure))


if __name__=='__main__':
    main()
