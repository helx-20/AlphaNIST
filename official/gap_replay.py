"""Cross collision-rebuild cadence with the predictive horizon. Isolated replay, no solver-step changes."""
from pathlib import Path
import inspect,os,re
import root_replay as base
from root_replay import BASE,program,digest,choose,PREVIOUS,CONTROL,COLLECT,MOTION,LIFT,FIVE,READER,EVAL,GUARD,BANK
DESIGN='d6579df12d83eacaf58523f0d5bffb86300d5d0dcb8f60bf75a4637d75ce426b'
ARCHIVE='b1c7d096f9e3dce97f2e3815c24e14fa32d98f4254a2ee997d755df83146d721'
COUNTER='0d1b690116656acffa5bb184aa3b6c4ffa8e1d03f9c7040ea87e27623db0a107'
PINS={'SUBSTEP_PLAN_CN.md':DESIGN,'root_replay.py':ARCHIVE,'dt_counter.py':COUNTER,'evaluate.py':EVAL,
      'case_replay.py':READER,'guard.py':GUARD,'five.py':FIVE,'case_mechanics.py':COLLECT,'case_motion.py':MOTION,
      'case_lift.py':LIFT,'pose_replay.py':PREVIOUS,'envelope_replay.py':CONTROL}
ENGINE={'newton_backend.py':'3cc78190601e36b59939d7e43df1d5f458d95997f68f9f1496c9160f8aa844f6',
        'mjwarp_solver.py':'019b109bc06b604ee747b1a66188259b4c1fb6c1c8fe87736e56d136dacfdda9',
        'newton_manager_cfg.py':'03074db1283ab1be67f80027b94a055b9bd4fd1bd9443dba1948c523e2e73343',
        'solver_mujoco.py':'cab5adebd5de2a5c2d192c41ba78ad38433420675f7873dcb14155a90cbc4cfa'}


PROFILE='4517cfb3e11b8b0e4d1d5b4fbb99b9faed3e1ee94e83ae39687fcee67cc63a4b'
PIPELINE='4baac50a19670a6ed5ec2e36c67128c54df7de5e3d7162b1f4f3f7f5025fe207'
PINS['HORIZON_PLAN_CN.md']=PROFILE


def parameters(key):
    assert key in ('a','b','c','d')
    return 8,0 if key in 'ab' else 2


def ahead(key):
    parameters(key)
    return .01 if key in 'ac' else .0025


def route(before,period,forecast):
    # The incoming value remains visible to dt_counter; only the collision query sees forecast.
    assert period in (.01,.0025) and forecast in (.01,.0025)
    def collision(*args,**kw):
        assert kw['dt']==period
        kw['dt']=forecast
        return before(*args,**kw)
    collision._pair=(period,forecast)
    return collision


def pair(cls,period,forecast):
    if not isinstance(cls,type):
        cls=cls._resolve()
    assert isinstance(cls,type) and not getattr(cls,'_gap_hook',False)
    old=cls.create_collision_pipeline
    def build(self,**kw):
        p=old(self,**kw)
        assert p._speculative_enabled and p.speculative_contact_gap_max==.01
        assert digest(Path(inspect.getfile(type(p))))==PIPELINE
        p.collide=route(p.collide,period,forecast)
        self._gap_route=p.collide
        return p
    cls.create_collision_pipeline=build
    cls._gap_hook=True
    return cls


def args(out):
    m=re.fullmatch(r'(pilot|formal)([a-d])([12])([a-z])\.pt',out.name)
    assert m and out.parent.name=='case120gap'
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
    period=(every or n)*(.01/n)
    assert physics.collision_cfg.speculative_contact_gap_max==.01
    cls=pair(solver.class_type,period,ahead(key))
    install(cls,n,period)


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
    assert core.solver_ops._gap_route._pair==((every or n)*(.01/n),ahead(key))
    print('GAP_ROUTE',key,rep,*core.solver_ops._gap_route._pair,PIPELINE,flush=True)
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
