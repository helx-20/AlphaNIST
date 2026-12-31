"""Run the policy to termination on independent, clock-instrumented IsaacLab processes."""
from pathlib import Path
import inspect,os,re,hashlib
from bank_probe import (MODEL,BASE,KEY,KEYS,COLS,AUX,INITIAL,BLOCK,LANES,INIT,STREAMS,
                        PINS as ORIGINAL,ENGINE,BANK,digest,bank_rows,follow,coefficients,
                        MU,backend as normal_backend,code_for)
PINS={**ORIGINAL,'bank_probe.py':'5d46bb31411937308400c78f090df0549ba2014bf45071ed58e3aa6782b05c44',
      'CONTACT_CLOCK_CN.md':'b37652896cc43ce563e1ca534652da341ad124910d2caf34cede7cf7597c2bfd',
      'dt_counter.py':'0d1b690116656acffa5bb184aa3b6c4ffa8e1d03f9c7040ea87e27623db0a107'}
MODES={'a':0,'d':2,'e':1}
GPU=(6,2,3,4,5)


def args(output):
    m=re.fullmatch(r'(f[0-4])([ade])([12])([a-z])\.pt',output.name)
    assert m is not None and output.parent.name=='case120clock'
    return m.groups()


def timings(k):
    f=MODES[k] or 8
    return .00125*f,[375*32//f,375*32,0,0]


def configure(cfg,k):
    from dt_counter import install
    physics=cfg.sim.physics
    assert (cfg.sim.dt,cfg.decimation)==(.01,4)
    assert (physics.num_substeps,physics.collision_decimation)==(8,0)
    assert not physics.deterministic and physics.deterministic_mode=='not_guaranteed'
    assert physics.collision_cfg.speculative_contact_gap_max==.01
    solver=physics.solver_cfg
    assert not solver.use_mujoco_cpu and not solver.use_mujoco_contacts and not solver.disable_sensors
    assert (solver.nconmax,solver.njmax)==(256,1024)
    assert physics.collision_cfg.rigid_contact_max==5000000
    physics.collision_decimation=MODES[k]
    install(solver.class_type,8,timings(k)[0])


def backend(raw,k):
    b=normal_backend(raw,'n')
    core=raw.sim.backend_manager.backend
    h=(core.num_substeps,core.cfg.collision_decimation,core.dt,core.solver_dt)
    assert h==(8,MODES[k],.01,.00125)
    assert raw.step_dt==.04 and core.solver_ops._clock_counts is not None
    period,_=timings(k)
    b.update(decimation=MODES[k],solver_dt=core.solver_dt,period=period)
    return b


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
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(GPU[bid])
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
        clock=raw.sim.backend_manager.backend.solver_ops._clock_counts
        before=clock.numpy().copy()
        x=follow(env,raw,actor,'scale',0,draw,ids)
        calls=(clock.numpy().copy()-before).tolist()
        assert calls==timings(arm)[1],(j,calls,timings(arm))
        x['calls']=calls
        print('CONTACT_TICKS',j,*calls,flush=True)
        assert torch.equal(friction,coefficients(raw))
        x.update(seed=base+i,block=base,j=j,slots=src,q=q.cpu(),bank=sig,friction=friction,draw=draw)
        print('SOLVE_BATCH',j,base,i,len(x['path']),x['y'].sum(0).tolist(),flush=True)
        rows.append(x)
        import gc
        gc.collect()
    assert len(rows)==8 and backend(raw,arm)==engine
    d=dict(device=str(torch.cuda.get_device_name()),ordinal=GPU[bid],engine=engine,arm=arm,rep=rep,ver=ver,phase=phase,pins=PINS,collector=digest(Path(__file__)),
           model=MODEL,initial=list(INITIAL),flags=list(KEYS),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    output=Path(os.environ['RESULT'])
    phase,arm,_,_=args(output)
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert output.parent.parent==bank.parents[2] and not output.exists() and phase==os.environ['MECH_PHASE']
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(GPU[int(phase[1])])
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    base=BASE/'evaluate.py'
    exec(compile(code_for(base.read_text()),str(base),'exec'),
         dict(__name__='__main__',__file__=str(base),run=run,arm=arm,configure_probe=configure))


if __name__=='__main__':
    main()
