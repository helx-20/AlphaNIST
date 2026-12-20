"""Run only the pinned Isaac Lab NIST task. CLI args follow --rl_library rsl_rl."""
import os
import sys
import warp as wp
wp.config.enable_backward = False
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints import run_train_cli
from commit_guard import install

factor = float(os.environ['NIST_CAP'])
if factor not in (0., .6, .9):
    raise ValueError(factor)

original = OnPolicyRunner.learn
def learn(self, **kwargs):
    cfg = self.env.unwrapped.cfg.events.reset_strategies.params
    assert 'solver_fault' in cfg['monitor_exclude_terms']
    print('CAP', factor, flush=True)
    if checkpoint := os.getenv("NIST_CONTINUE"):
        if os.getenv("NIST_REWARD") not in ("five", "five-official"):
            raise ValueError("Continuation currently supports five tasks only")
        from continuation import restore
        restore(self, checkpoint, factor)
    if prefix := os.getenv("NIST_RISK_PREFIX"):
        if factor or not checkpoint or os.getenv("NIST_RJ40")!="1" or os.getenv("NIST_REWARD")!="five-official":
            raise ValueError("Risk comparison needs uncapped five-official RJ40 continuation")
        from risk_start import enable
        enable(self.env,prefix,checkpoint,os.environ["NIST_RISK_MODE"])
    finish = install(self, factor)
    original(self, **kwargs)
    finish()
OnPolicyRunner.learn = learn

import gymnasium as gym
make = gym.make
def nist_make(task, **kwargs):
    if task == 'IsaacContrib-NIST-Franka':
        if os.getenv("NIST_REWARD"):
            if os.environ["NIST_REWARD"] in ("five", "five-official"):
                from five import configure
            elif os.environ["NIST_REWARD"] == "gear-v0r":
                from shaped import configure
            else:
                raise ValueError("Unknown reward")
            if os.environ["NIST_REWARD"] == "five-official":
                configure(kwargs["cfg"], official=True)
                if os.getenv("NIST_RJ40") == "1":
                    from priority import enable
                    enable(kwargs["cfg"])
            else:
                configure(kwargs["cfg"])
        params = kwargs['cfg'].events.reset_strategies.params
        params['monitor_exclude_terms'] = ['solver_fault']
    return make(task, **kwargs)
gym.make = nist_make
args = ['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',*sys.argv[1:]]
raise SystemExit(run_train_cli(args))
