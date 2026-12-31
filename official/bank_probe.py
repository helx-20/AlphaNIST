"""Isolate solver determinism. All three arms retain the original unsorted collision pipeline. One arm and replicate per fresh interpreter, shared data, no optimization."""
from pathlib import Path
from case_lift import SEEDS,draw as draw_slots
import json
import hashlib,os,re
from ease_replay import (BASE,EVAL,READER,GUARD,PREVIOUS,MODEL,DESIGN,BANK,FIVE,STREAMS,KEY,LANES,INIT,BLOCK,
                         MOTION,LIFT,COLLECT,OBSERVER,KEYS,INITIAL,COLS,AUX,digest,panel,program,follow,coefficients,scheduled)
PINS={'ease_replay.py':'5a89372ebd3cac0ab4905fb8492d7bde58269789fb6f77a531c2b33a76eabdda',
      'evaluate.py':EVAL,'case_replay.py':READER,'guard.py':GUARD,'five.py':FIVE,'case_mechanics.py':COLLECT,
      'case_motion.py':MOTION,'case_lift.py':LIFT,'pose_replay.py':PREVIOUS,'follow_replay.py':OBSERVER,
      'envelope_replay.py':'05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c',
      'tapeDesign120.json':DESIGN}
ENGINE={'newton_backend.py':'3cc78190601e36b59939d7e43df1d5f458d95997f68f9f1496c9160f8aa844f6',
        'mjwarp_solver.py':'019b109bc06b604ee747b1a66188259b4c1fb6c1c8fe87736e56d136dacfdda9',
        'newton_manager_cfg.py':'03074db1283ab1be67f80027b94a055b9bd4fd1bd9443dba1948c523e2e73343',
        'solver_mujoco.py':'cab5adebd5de2a5c2d192c41ba78ad38433420675f7873dcb14155a90cbc4cfa'}
MODES={'n':(False,False),'s':(False,True),'d':(True,True)}
MU='ac30e9987d78b2ddb3f7d21b1413029734fea8488009b148f865ea08b35a16f0'


def args(output):
    m=re.fullmatch(r'(f[0-4])([nsd])([12])([a-z])\.pt',output.name)
    assert m is not None and output.parent.name=='case120band'
    return m.groups()


def bank_rows(root,bid):
    """Same per-batch draw as the full audit. Regenerate in the worker, verify against original records on the reader."""
    import torch
    file=BASE/'tapeDesign120.json'
    assert digest(file)==DESIGN
    a=json.loads(file.read_bytes())
    assert a['model']==MODEL and a['source']==READER and len(a['records'])==40
    seed=SEEDS[bid]
    path=root/'fiveBanks'/str(seed)/'bank.pt'
    sig=digest(path)
    b=torch.load(path,weights_only=True,map_location='cpu')
    assert b['state'].shape==(INIT,72) and b['cells'].shape==(INIT,)
    for i in range(8):
        src=a['records'][8*bid+i]
        assert src['order']==bid and src['group']==i and src['proof']['bank']==sig
        slots=torch.from_numpy(draw_slots(b['cells'],seed+i))
        yield b,sig,seed,i,slots


def keep_collision_order(cls):
    """Local diagnostic process only. Leave the solver's requested mode untouched."""
    if not isinstance(cls,type):
        assert isinstance(cls,str)
        cls=cls._resolve()
    assert isinstance(cls,type)
    old=cls.create_collision_pipeline
    assert not getattr(old,'_preserve_collision',False)
    def build(self,**kwargs):
        assert kwargs.get('deterministic') is True
        kwargs['deterministic']=False
        return old(self,**kwargs)
    build._preserve_collision=True
    cls.create_collision_pipeline=build


def configure(cfg,k):
    deterministic,skip=MODES[k]
    physics=cfg.sim.physics
    assert not physics.deterministic and physics.deterministic_mode=='not_guaranteed'
    solver=physics.solver_cfg
    assert not solver.use_mujoco_cpu and not solver.use_mujoco_contacts and not solver.disable_sensors
    assert (solver.nconmax,solver.njmax)==(256,1024)
    assert physics.collision_cfg.rigid_contact_max==5000000
    if skip:
        solver.disable_sensors=True
    if deterministic:
        physics.deterministic_mode='run_to_run'
        keep_collision_order(solver.class_type)


def backend(raw,k):
    import warp as wp,mujoco,inspect
    core=raw.sim.backend_manager.backend
    d,s=MODES[k]
    want=wp.DeterministicMode.RUN_TO_RUN if d else wp.DeterministicMode.NOT_GUARANTEED
    v=core.solver
    bit=int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    modes=[int(model.opt.disableflags) for model in (v.mj_model,v.mjw_model)]
    print('SOLVE_ENGINE',k,core.deterministic_mode,v._deterministic,core.collision_pipeline.deterministic,
          bit,modes,flush=True)
    assert core.deterministic_mode==want==v._deterministic
    assert not core.collision_pipeline.deterministic
    reducer=core.collision_pipeline.narrow_phase.global_contact_reducer
    assert not reducer.deterministic and reducer.capacity==90000000
    assert int(core.model.rigid_contact_max)==5000000
    assert bool(getattr(type(core.solver_ops).create_collision_pipeline,'_preserve_collision',False))==d
    print('SOLVE_CONTACTS',int(core.model.rigid_contact_max),int(reducer.capacity),int(reducer.deterministic),flush=True)
    assert all(bool(m&bit)==s for m in modes)
    paths=[Path(inspect.getfile(type(x))) for x in (core,core.solver_ops,core.cfg,v)]
    checks={p.name:digest(p) for p in paths}
    assert checks==ENGINE,checks
    return dict(mode=str(want),sort=False,solver=d,capacity=int(reducer.capacity),rigid=int(core.model.rigid_contact_max),skip=s,bit=bit,mask=modes,engine=checks)


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    phase,arm,rep,ver=args(output)
    assert phase==os.environ['MECH_PHASE'] and raw.num_envs==LANES and seed==STREAMS[0]
    assert int(env.max_episode_length)==375
    engine=backend(raw,arm)
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    root=bank.parents[2]
    model=root/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    ids=torch.arange(LANES,device=env.device)
    rows=[]
    bid=int(phase[1])
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(1+bid)
    for j,(b,sig,base,i,src) in enumerate(bank_rows(root,bid),8*bid):
        draw=121600+j
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        slots=src.to(env.device)
        acc.state_data.copy_(state)
        acc.state_cell_indices.copy_(cells)
        assert torch.equal(cells[slots]%5,ids//BLOCK)
        def force(*argv,**kw):
            return reset(*argv,state_ids=slots,**kw)
        torch.manual_seed(draw+48000)
        acc._sampler.reset=force
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,slots) and torch.equal(acc.state_data[slots],state[slots])
        assert torch.equal(variant.variant_ids.long(),desired)
        assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
        q=raw.scene['robot'].data.joint_pos.torch.clone()
        assert torch.equal(q,state[slots,13:22])
        friction=coefficients(raw)
        assert hashlib.sha256(friction.numpy().tobytes()).hexdigest()==MU
        torch.manual_seed(draw+50000)
        x=follow(env,raw,actor,'scale',0,draw,ids)
        assert torch.equal(friction,coefficients(raw))
        x.update(seed=base+i,block=base,j=j,slots=src,q=q.cpu(),bank=sig,friction=friction,draw=draw)
        print('SOLVE_BATCH',j,base,i,len(x['path']),x['y'].sum(0).tolist(),flush=True)
        rows.append(x)
        import gc
        gc.collect()
    assert len(rows)==8 and backend(raw,arm)==engine
    d=dict(device=str(torch.cuda.get_device_name()),ordinal=1+bid,engine=engine,arm=arm,rep=rep,ver=ver,phase=phase,pins=PINS,collector=digest(Path(__file__)),
           model=MODEL,initial=list(INITIAL),flags=list(KEYS),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def code_for(text):
    before='        cfg.scene.num_envs = n'
    code=program(text)
    assert code.count(before)==1
    return code.replace(before,before+'\n        configure_probe(cfg,arm)')


def main():
    bank=Path(os.environ['MIXED_BANK'])
    output=Path(os.environ['RESULT'])
    phase,arm,_,_=args(output)
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert output.parent.parent==bank.parents[2] and not output.exists() and phase==os.environ['MECH_PHASE']
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(1+int(phase[1]))
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    base=BASE/'evaluate.py'
    exec(compile(code_for(base.read_text()),str(base),'exec'),
         dict(__name__='__main__',__file__=str(base),run=run,arm=arm,configure_probe=configure))


if __name__=='__main__':
    main()
