"""Run the exact evaluation factory with a stub scene. Check both configure calls and three branches."""
import ast
from types import SimpleNamespace as Bag
from solve_probe import BASE,code_for,configure,MODES
import five


def main():
    filename=BASE/'evaluate.py'
    code=code_for(filename.read_text())
    tree=ast.parse(code)
    fn,=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='random_start']
    inner=compile(ast.Module(body=[fn],type_ignores=[]),str(filename),'exec')
    old=five.configure
    try:
        for k,(yes,skip) in MODES.items():
            calls=[]
            def setup(z):
                assert z is cfg
                calls.append('five')
            def probe(z,a):
                assert z is cfg and a==k
                calls.append('probe')
                configure(z,a)
            five.configure=setup
            solver=Bag(use_mujoco_cpu=False,use_mujoco_contacts=False,disable_sensors=False,nconmax=256,njmax=1024)
            class Dummy:
                def create_collision_pipeline(self,**kw):
                    return kw
            class Delayed(str):
                __slots__=()
                def _resolve(self):
                    return Dummy
            solver.class_type=Delayed("Dummy") if yes else Dummy
            phys=Bag(deterministic=False,deterministic_mode='not_guaranteed',solver_cfg=solver,
                     collision_cfg=Bag(rigid_contact_max=5000000))
            cfg=Bag(scene=Bag(),events=Bag(reset_strategies=Bag(params={})),sim=Bag(physics=phys))
            env=dict(five=True,gear=False,mixed='bank',five_seconds=15,n=2560,arm=k,configure_probe=probe,
                     make=lambda task,**kw:kw['cfg'])
            exec(inner,env)
            assert env['random_start']('IsaacContrib-NIST-Franka',cfg=cfg) is cfg
            assert calls==['five','probe'] and cfg.scene.num_envs==2560
            assert cfg.events.reset_strategies.params==dict(monitor_exclude_terms=['solver_fault'])
            assert phys.deterministic_mode==('run_to_run' if yes else 'not_guaranteed')
            assert Dummy().create_collision_pipeline(deterministic=yes,capacity=90000000)==dict(deterministic=False,capacity=90000000)
            assert solver.disable_sensors==skip and cfg.episode_length_s==15.
    finally:
        five.configure=old
    print('solver-only factory: native five-task setup before each of three probe arms')


if __name__=='__main__':
    main()
