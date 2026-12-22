"""Run only the pinned Isaac Lab NIST task. CLI args follow --rl_library rsl_rl."""
import os
import sys
from run_event import event
import warp as wp
wp.config.enable_backward = False
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints import run_train_cli
from commit_guard import install

factor = float(os.environ['NIST_CAP'])
if factor not in (0., .6, .9):
    raise ValueError(factor)

light=os.getenv('NIST_LIGHT')=='1'
trial=None
if os.getenv('NIST_SEARCH'):
    from search_trial import Trial
    trial=Trial.env()
if not trial and (os.getenv('NIST_EXTEND_LOCK') or int(os.getenv('NIST_LIGHT_OFFSET','0'))):
    raise ValueError('Extension requires a selected trial')
if light:
    arm=os.environ['NIST_RISK_MODE']
    if (factor or arm not in ('control','tree') or os.getenv('NIST_REWARD')!='five-official'
        or os.getenv('NIST_PPO_REDUCTION')!='loss' or os.getenv('NIST_RJ40','0')!='0'
        or not all(os.getenv(s) for s in ('NIST_TARGET_DIR','NIST_RISK_PREFIX','NIST_CONTINUE'))
        or any(os.getenv(s) for s in ('NIST_COMBINED','NIST_HALF','NIST_CONTROL_PROBE_MODEL'))
        or (arm=='tree')!=bool(os.getenv('NIST_BRANCH_CAUSE'))
        or (arm=='tree')!=bool(os.getenv('NIST_SPLIT_AUDIT'))):
        raise ValueError('Expected the original reward, uniform starts and paired lightweight arms')
negative=os.getenv('NIST_REWARD')=='five-failure'
if negative:
    mode=os.environ['NIST_RISK_MODE']
    if (factor or not os.getenv('NIST_TARGET_DIR') or not os.getenv('NIST_CONTINUE') or
        os.getenv('NIST_RJ40','0')!='0' or mode not in ('control','tree') or
        (mode=='tree')!=(os.getenv('NIST_COMBINED')=='1') or
        (mode=='tree')!=(os.getenv('NIST_PPO_REDUCTION')=='loss')):
        raise ValueError('Use the matched ordinary or combined finite-horizon design')

original = OnPolicyRunner.learn
def learn(self, **kwargs):
    cfg = self.env.unwrapped.cfg.events.reset_strategies.params
    assert 'solver_fault' in cfg['monitor_exclude_terms']
    print('CAP', factor, flush=True)
    if checkpoint := os.getenv("NIST_CONTINUE"):
        if os.getenv("NIST_REWARD") not in ("five", "five-official", "five-failure"):
            raise ValueError("Continuation currently supports five tasks only")
        from continuation import restore
        restore(self, checkpoint, factor)
        if light:
            a=self.alg
            assert self.is_distributed and self.env.num_envs==4096
            assert self.env.max_episode_length==350 and not self.env.unwrapped.cfg.is_finite_horizon
            assert (a.gamma,a.lam,a.entropy_coef,a.desired_kl)==(.995,.9,trial.entropy if trial else .006,.01)
            assert a.storage.num_transitions_per_env==32
            event('LIGHT_START',arm,self.env.unwrapped.cfg.seed,self.current_learning_iteration,
                  a.gamma,a.lam,a.entropy_coef,a.desired_kl,flush=True)
        if negative:
            from failure_only import initialize
            assert self.current_learning_iteration==53001 and self.is_distributed
            initialize(self.alg,int(self.env.unwrapped.cfg.seed))
    if prefix := os.getenv("NIST_RISK_PREFIX"):
        if factor or not checkpoint or os.getenv("NIST_RJ40","0") not in ("0","1") or os.getenv("NIST_REWARD") not in ("five-official","five-failure"):
            raise ValueError("Risk comparison needs uncapped five-task continuation with a known task quota")
        from risk_start import enable
        mode=os.environ["NIST_RISK_MODE"]
        reference=os.getenv("NIST_CONTROL_PROBE_MODEL")
        if reference:
            from pathlib import Path
            if mode!='control' or Path(reference).name!=Path(checkpoint).name:
                raise ValueError("Only the matched control may probe a different policy at the same iteration")
            print("CONTROL_PROBE_REFERENCE", reference, flush=True)
        catalog_seed=None
        if trial and trial.offset:
            from pathlib import Path
            from extension_source import probe
            assert not reference and self.current_learning_iteration==54001
            seed=int(self.env.unwrapped.cfg.seed)
            stamp=os.environ['NIST_EXTEND_LOCK']
            reference,catalog_seed=probe(Path(prefix).parent.parent/'target20',trial,checkpoint,seed,stamp)
            event('EXTEND_START',trial.stem,seed,catalog_seed,stamp,flush=True)
        enable(self.env,prefix,reference or checkpoint,mode,catalog_seed=catalog_seed)
    if os.getenv("NIST_TARGET_DIR"):
        if not os.getenv("NIST_RISK_PREFIX"):
            raise ValueError("Missing target reset configuration")
        kwargs['init_at_random_ep_len']=False
    finish = install(self, factor)
    original(self, **kwargs)
    finish()
OnPolicyRunner.learn = learn

import gymnasium as gym
make = gym.make
def nist_make(task, **kwargs):
    if task == 'IsaacContrib-NIST-Franka':
        if os.getenv("NIST_REWARD"):
            if os.environ["NIST_REWARD"] in ("five", "five-official", "five-failure"):
                from five import configure
            elif os.environ["NIST_REWARD"] == "gear-v0r":
                from shaped import configure
            else:
                raise ValueError("Unknown reward")
            if negative:
                configure(kwargs["cfg"], failure_only=True)
            elif os.environ["NIST_REWARD"] == "five-official":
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
if trial:
    args.append(f'agent.algorithm.entropy_coef={trial.entropy}')
if negative:
    args.append('agent.algorithm.gamma=1.0')
raise SystemExit(run_train_cli(args))
