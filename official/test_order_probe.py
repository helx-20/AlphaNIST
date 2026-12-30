from types import SimpleNamespace as NS
from pathlib import Path
from itertools import product
from order_probe import MODES,configure,BASE,args,PINS,digest,code_for


def dummy():
    solver=NS(use_mujoco_cpu=False,use_mujoco_contacts=False,disable_sensors=False,nconmax=256,njmax=1024)
    contact=NS(rigid_contact_max=5000000)
    physics=NS(deterministic=False,deterministic_mode='not_guaranteed',solver_cfg=solver,collision_cfg=contact)
    return NS(sim=NS(physics=physics))


def reject(f):
    try:
        f()
    except (KeyError,AssertionError):
        return
    raise AssertionError('unexpected acceptance')


def test():
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    code=code_for((BASE/'evaluate.py').read_text())
    compile(code,'evaluate','exec')
    assert code.count('configure(cfg,arm)')==1 and code.index('configure(cfg,arm)')<code.index('return make(task, **kwargs)')
    assert 'run(self,torch,TASKS' in code
    for k in MODES:
        cfg=dummy()
        configure(cfg,k)
        p=cfg.sim.physics
        assert p.solver_cfg.disable_sensors==(k!='n')
        assert p.deterministic_mode==('run_to_run' if k=='d' else 'not_guaranteed')
        for name,out in [('deterministic',True),('deterministic_mode','run_to_run'),('njmax',512),('nconmax',32),
                         ('use_mujoco_contacts',True),('use_mujoco_cpu',True),('disable_sensors',True),
                         ('rigid_contact_max',4500000)]:
            cfg=dummy()
            p=cfg.sim.physics
            obj=next(o for o in (p,p.solver_cfg,p.collision_cfg) if hasattr(o,name))
            setattr(obj,name,out)
            reject(lambda:configure(cfg,k))
    for vals in product(('pilot','formal'),'nsd','12','az'):
        assert args(Path('case120order')/(''.join(vals)+'.pt'))==vals
    for v in ('case120ease/pilotn1a.pt','case120order/formalz1a.pt','case120order/pilotn3a.pt','case120order/formald2a.csv'):
        reject(lambda:args(Path(v)))
    print('OK 3 branches, 24 mutations, 24 distinct launches, 4 invalid outputs')


if __name__=='__main__':
    test()
