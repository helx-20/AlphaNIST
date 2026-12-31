"""Keep first commands and action times fixed. Vary Newton solver resolution and collision update frequency in a separate process."""
from pathlib import Path
import inspect,os,re
import root_replay as base
from root_replay import BASE,program,digest,choose,PREVIOUS,CONTROL,COLLECT,MOTION,LIFT,FIVE,READER,EVAL,GUARD,BANK
DESIGN='d6579df12d83eacaf58523f0d5bffb86300d5d0dcb8f60bf75a4637d75ce426b'
ARCHIVE='b1c7d096f9e3dce97f2e3815c24e14fa32d98f4254a2ee997d755df83146d721'
COUNTER='e7f40ba1e79265b6fab86b5a2883913c1f1aa61090d630ec5a09b78d2b5acf2b'
PINS={'SUBSTEP_PLAN_CN.md':DESIGN,'root_replay.py':ARCHIVE,'dt_counter.py':COUNTER,'evaluate.py':EVAL,
      'case_replay.py':READER,'guard.py':GUARD,'five.py':FIVE,'case_mechanics.py':COLLECT,'case_motion.py':MOTION,
      'case_lift.py':LIFT,'pose_replay.py':PREVIOUS,'envelope_replay.py':CONTROL}
ENGINE={'newton_backend.py':'3cc78190601e36b59939d7e43df1d5f458d95997f68f9f1496c9160f8aa844f6',
        'mjwarp_solver.py':'019b109bc06b604ee747b1a66188259b4c1fb6c1c8fe87736e56d136dacfdda9',
        'newton_manager_cfg.py':'03074db1283ab1be67f80027b94a055b9bd4fd1bd9443dba1948c523e2e73343',
        'solver_mujoco.py':'cab5adebd5de2a5c2d192c41ba78ad38433420675f7873dcb14155a90cbc4cfa'}


def parameters(key):
    assert key in ['a','b','c','d','e','f']
    i='abcdef'.index(key)
    n=(8,16,32)[i%3]
    return n,(0 if i<3 else n//4)


def args(out):
    m=re.fullmatch(r'(pilot|formal)([a-f])([12])([a-z])\.pt',out.name)
    assert m and out.parent.name=='case120dt'
    return m.groups()


def configure(cfg,key):
    from dt_counter import install
    physics=cfg.sim.physics
    assert (cfg.sim.dt,cfg.decimation)==(.01,4)
    assert (physics.num_substeps,physics.collision_decimation)==(8,0)
    assert not physics.deterministic and physics.deterministic_mode=='not_guaranteed'
    solver=physics.solver_cfg
    assert not solver.use_mujoco_cpu and not solver.use_mujoco_contacts and not solver.disable_sensors
    assert (solver.nconmax,solver.njmax)==(256,1024)
    assert physics.collision_cfg.rigid_contact_max==5000000
    n,every=parameters(key)
    physics.num_substeps=n
    physics.collision_decimation=every
    install(solver.class_type,n,(every or n)*(.01/n))


def run(self,torch,TASKS,bank,output,seed):
    import numpy as np
    phase,key,rep,letter=args(output)
    assert phase==os.environ['MECH_PHASE']
    n,every=parameters(key)
    raw=self.env.unwrapped
    core=raw.sim.backend_manager.backend
    assert (core.num_substeps,core.cfg.collision_decimation,core.dt,core.solver_dt)==(n,every,.01,.01/n)
    assert raw.step_dt==.04 and not core.collision_pipeline.deterministic
    assert core.collision_pipeline.narrow_phase.global_contact_reducer.capacity==90000000
    paths=[Path(inspect.getfile(type(x))) for x in (core,core.solver_ops,core.cfg,core.solver)]
    checks={p.name:digest(p) for p in paths}
    assert checks==ENGINE,checks
    print('DT_ENGINE',key,rep,n,every,digest(Path(__file__)),digest(BASE/'dt_counter.py'),flush=True)
    probe=base.probe
    clock=core.solver_ops._clock_counts
    log=[]
    def measured(*a,**kw):
        start=clock.numpy().copy()
        out=probe(*a,**kw)
        delta=clock.numpy().copy()-start
        target=[4*n//(every or n),4*n,0,0]
        assert np.array_equal(delta,target),(delta,target)
        log.append(delta.tolist())
        return out
    base.probe=measured
    try:
        base.run(self,torch,TASKS,bank,output,seed)
    finally:
        base.probe=probe
    assert len(log)==(60 if phase=='formal' else 20)
    print('DT_VERIFIED',key,rep,len(log),*log[0],flush=True)


def code_for(text):
    before='        cfg.scene.num_envs = n'
    code=program(text)
    assert code.count(before)==1
    return code.replace(before,before+'\n        configure_clock(cfg,arm)')


def main():
    bank=Path(os.environ['MIXED_BANK'])
    output=Path(os.environ['RESULT'])
    phase,arm,_,_=args(output)
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert output.parent.parent==bank.parents[2] and not output.exists() and phase==os.environ['MECH_PHASE']
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    file=BASE/'evaluate.py'
    exec(compile(code_for(file.read_text()),str(file),'exec'),
         dict(__name__='__main__',__file__=str(file),run=run,arm=arm,configure_clock=configure))


if __name__=='__main__':
    main()
