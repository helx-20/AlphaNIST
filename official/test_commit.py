from types import SimpleNamespace as NS
from pathlib import Path
import tempfile
import torch
from commit_guard import install, flush_window, split_totals
from guard import limits

def test(fault, multi=False):
    rank = torch.distributed.get_rank() if multi else 0
    unit = limits('cpu',1.).expand(2,7)
    vel = unit.clone()
    arm = NS(actuator_velocity_limit=vel,stiffness=1.,damping=1.)
    action = NS(_joint_names=[f'panda_joint{i}' for i in range(1,8)],_scale=1.)
    robot = NS(actuators={'panda_arm':arm},data=NS(soft_joint_vel_limits=NS(torch=vel)))
    now = 0
    def step(a):
        nonlocal now
        now += 1
        return a,None,torch.tensor([now==2,now==(3 if not multi or rank else 2)]),{}
    def flags(k):
        return torch.tensor([False, fault and (not multi or rank==1) and now==3 and k=='solver_fault'])
    term=NS(get_term=flags,get_term_cfg=lambda k:NS(func=NS(_joint_ids=slice(None))))
    raw=NS(termination_manager=term,scene={'robot':robot},action_manager=NS(get_term=lambda k:action))
    a=torch.zeros(2,8)
    env=NS(num_envs=2,device='cpu',step=step,unwrapped=raw,clip_actions=None,max_episode_length=3,get_observations=lambda:a)
    alg=NS(update=lambda:None,actor=lambda x,**kw:a,learning_rate=.0001)
    runner=NS(env=env,alg=alg,save=lambda p,i:Path(p).write_bytes(b'ok'),is_distributed=multi)
    finish=install(runner,.9)
    with tempfile.TemporaryDirectory() as root:
        path=Path(root)/'model.pt'
        env.step(a)
        alg.update()
        if rank==0: runner.save(path)
        env.step(a)
        alg.update()
        assert not path.exists()
        if rank==0: runner.save(Path(root)/"final.pt")
        try:
            finish()
        except RuntimeError as e:
            assert fault and 'SOLVER_FAULT' in str(e)
        else:
            assert not fault
        assert (Path(root)/"final.pt").exists() == (not fault and rank==0)
        assert path.exists() == (not fault and rank==0)

if __name__ == '__main__':
    import os
    multi = int(os.getenv('WORLD_SIZE','1'))==2
    if multi:
        torch.distributed.init_process_group('gloo')
    with torch.inference_mode():
        metrics = torch.ones(5,5,dtype=torch.float64)
    assert metrics.is_inference() and not torch.is_inference_mode_enabled()
    for tick in (3200,6400):
        values = flush_window(metrics, tick, multi, not multi or torch.distributed.get_rank()==0)
        assert (values == (2 if multi else 1)).all() and not metrics.any()
        with torch.inference_mode():
            metrics.add_(1)
    rank = torch.distributed.get_rank() if multi else 0
    assert split_totals(7 + rank, 'cpu', multi) == ([7, 8] if multi else [7])
    test(False,multi)
    test(True,multi)
    if multi:
        torch.distributed.destroy_process_group()
