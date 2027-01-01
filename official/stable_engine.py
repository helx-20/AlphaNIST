"""Process-local run-to-run solves, no change to collision sorting, contact limits or force rules."""
import hashlib
from pathlib import Path


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ENGINE={'newton_backend.py':'3cc78190601e36b59939d7e43df1d5f458d95997f68f9f1496c9160f8aa844f6',
        'mjwarp_solver.py':'019b109bc06b604ee747b1a66188259b4c1fb6c1c8fe87736e56d136dacfdda9',
        'newton_manager_cfg.py':'03074db1283ab1be67f80027b94a055b9bd4fd1bd9443dba1948c523e2e73343',
        'solver_mujoco.py':'cab5adebd5de2a5c2d192c41ba78ad38433420675f7873dcb14155a90cbc4cfa'}
MODES={'n':(False,False),'s':(False,True),'d':(True,True)}
def keep_collision_order(cls):
    """Leave the solver's requested mode untouched."""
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


def configure(cfg,k='d'):
    deterministic,skip=MODES[k]
    physics=cfg.sim.physics
    assert not physics.deterministic and physics.deterministic_mode=='not_guaranteed'
    solver=physics.solver_cfg
    assert not solver.use_mujoco_cpu and not solver.use_mujoco_contacts and not solver.disable_sensors
    assert (solver.nconmax,solver.njmax)==(256,1024)
    assert physics.collision_cfg.rigid_contact_max>=5000000
    if skip:
        solver.disable_sensors=True
    if deterministic:
        physics.deterministic_mode='run_to_run'
        keep_collision_order(solver.class_type)


def backend(raw,k='d'):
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
    assert not reducer.deterministic and reducer.capacity>=90000000
    assert int(core.model.rigid_contact_max)>=5000000
    assert bool(getattr(type(core.solver_ops).create_collision_pipeline,'_preserve_collision',False))==d
    print('SOLVE_CONTACTS',int(core.model.rigid_contact_max),int(reducer.capacity),int(reducer.deterministic),flush=True)
    assert all(bool(m&bit)==s for m in modes)
    paths=[Path(inspect.getfile(type(x))) for x in (core,core.solver_ops,core.cfg,v)]
    checks={p.name:digest(p) for p in paths}
    assert checks==ENGINE,checks
    return dict(mode=str(want),sort=False,solver=d,capacity=int(reducer.capacity),rigid=int(core.model.rigid_contact_max),skip=s,bit=bit,mask=modes,engine=checks)
