"""Two short PPO measurements from existing 55k and 58k ordinary checkpoints.

The original extension lock identifies the 66/67 training catalogs only.
The actual starting policy, optimizer and observation counts must correspond
to the requested checkpoint. No model from this diagnostic enters selection.
"""
import json
import os
from pathlib import Path
import shutil
import sys

import torch

from extension_source import parent,probe
from five_banks import BASE,BANKS,OLD
from joint_compare import verified
from kl_trace import FIELDS,Observer
from light_report import checkpoint
from run_event import event
from search_trial import Trial
from state_risk import check_disjoint,digest,load


LINEAGE='3ca25cb167822a512ee925a7e86708a31da82e101787ab26549780c2e63bb047'
TRAIN='166e82fbb9eb38e73d7512c4b188456729248c36e65070bff4574b52ce6ce999'
POINTS={55000:'b30bbddc32c433bcdd021d2620fd892d55e2a756107627423065f99caef3ad35',
        58000:'13ed6bf109a19f1b83d97564653371db130f939ecad0d8d17ff6765cca355470'}
UPDATES=100


def entry(root,at):
    assert at in POINTS
    trial=Trial('ordinary',68,5000,1000)
    name=trial.stem
    assert name=='ExtendOrdinaryS68U5000'
    path=Path(name+'.json')
    assert digest(path)==TRAIN
    log=path.with_suffix('.log')
    data=json.loads(path.read_bytes())
    assert data['log']==digest(log) and data['start']==OLD
    assert data['solver_faults']==data['entropy']==0
    point,=[r for r in data['trace'] if r['updates']==at-53000]
    file=verified(log,at,offset=1000)
    assert point['sha']==checkpoint(file,at-53000,0.)['sha']==POINTS[at]
    lr,={s['lr'] for s in load(file)['optimizer_state_dict']['param_groups']}
    target=root/'target20'
    folder=target/'diagnosis56'/f'ordinary{at}'
    return trial,data,file,lr,folder


def catalog(root,trial,source,seed):
    target=root/'target20'
    p,_=parent(target,trial,LINEAGE)
    assert digest(p)==OLD
    frozen,catalog_seed=probe(target,trial,p,seed,LINEAGE)
    assert digest(frozen)==BASE and catalog_seed==seed-2
    bank=trial.folder(target)/f'catalog-{catalog_seed}.pt'
    item,=[v for v in source['ranks'] if v['seed']==seed]
    assert digest(bank)==item['bank']
    d=load(bank)
    assert d['seed']==catalog_seed and d['material']==item['material']
    return frozen,bank,item


def prepare(root,at,create=False):
    trial,data,model,lr,folder=entry(root,at)
    previous=None
    catalogs=[]
    for s in trial.seeds:
        _,p,_=catalog(root,trial,data,s)
        group=load(p)
        for seed,sha in BANKS.items():
            ref=root/'fiveBanks'/str(seed)/'bank.pt'
            assert digest(ref)==sha
            check_disjoint(group,load(ref))
        if previous is not None:
            check_disjoint(group,previous)
        previous=group
        catalogs.append(p)
    if create:
        folder.mkdir(exist_ok=False,parents=True)
        for origin in catalogs:
            dest=folder/origin.name
            with origin.open('rb') as a,dest.open('xb') as b:
                shutil.copyfileobj(a,b)
            assert digest(origin)==digest(dest)
    return model,folder,lr


def launch():
    import warp as wp
    wp.config.enable_backward=False
    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.entrypoints import run_train_cli
    from commit_guard import install
    from continuation import restore
    from risk_start import enable
    from adaptive_launch import fingerprint

    at=int(os.environ['DIAG_AT'])
    prefix=Path(os.environ['NIST_RISK_PREFIX']).resolve()
    root=prefix.parent.parent
    trial,data,model,lr,folder=entry(root,at)
    assert Path(os.environ['NIST_CONTINUE']).resolve()==model.resolve()
    assert Path(os.environ['NIST_TARGET_DIR']).resolve()==folder.resolve()
    assert prefix==root/'rollouts'/'StableScale20'
    expected={'NIST_REWARD':'five-official','NIST_LIGHT':'1','NIST_CAP':'0',
              'NIST_RISK_MODE':'control','NIST_PPO_REDUCTION':'loss',
              'NIST_LIGHT_OFFSET':'1000','NIST_EXTEND_LOCK':LINEAGE}
    assert all(os.environ.get(k)==v for k,v in expected.items())
    assert not any(os.environ.get('NIST_'+k) for k in (
        'SEARCH','HALF','COMBINED','BRANCH_CAUSE','SPLIT_AUDIT','WARM_CHECK','CONTROL_PROBE_MODEL','RJ40'))
    make=gym.make
    learn=OnPolicyRunner.learn
    def create(task,**kw):
        if task=='IsaacContrib-NIST-Franka':
            from five import configure
            configure(kw['cfg'],official=True)
            kw['cfg'].events.reset_strategies.params['monitor_exclude_terms']=['solver_fault']
        return make(task,**kw)
    def traced(self,**kw):
        from torch import distributed as dist
        assert self.is_distributed and dist.get_world_size()==2 and kw['num_learning_iterations']==UPDATES
        env=self.env
        raw=env.unwrapped
        seed=int(raw.cfg.seed)
        assert seed==68+dist.get_rank() and env.num_envs==4096
        assert env.max_episode_length==350 and not raw.cfg.is_finite_horizon
        assert raw.cfg.events.reset_strategies.params['monitor_exclude_terms']==['solver_fault']
        restore(self,str(model),0.)
        alg=self.alg
        assert self.current_learning_iteration==at+1 and alg.learning_rate==lr
        assert (alg.gamma,alg.lam,alg.entropy_coef,alg.desired_kl,alg.clip_param)==(.995,.9,0.,.01,.2)
        assert alg.storage.num_transitions_per_env==32
        assert [int(v['step']) for v in alg.optimizer.state.values()]==[20*(at+1)]*45
        assert int(alg.actor.obs_normalizer.count)==8388739072+(at-53000)*262144
        ref,bank,item=catalog(root,trial,data,seed)
        assert digest(folder/bank.name)==digest(bank)
        enable(env,prefix,ref,'control',catalog_seed=seed-2)
        acc=raw.event_manager.get_term_cfg('reset_strategies').func
        target=acc.target_training
        assert target.signature==item['initial'] and target.material==item['material'] and target.sha==item['bank']
        assert not raw.episode_length_buf.any() and not hasattr(acc,'split_net')
        assert torch.equal(target.first,load(bank.parent/f'control-{seed}.pt')['first'])
        kw['init_at_random_ep_len']=False
        finish=install(self,0.)
        rng=dict(cpu=fingerprint(torch.get_rng_state()),gpu=fingerprint(torch.cuda.get_rng_state()))
        start=dict(at=at,sha=POINTS[at],seed=seed,initial=target.signature,bank=target.sha,
                   material=target.material,lr=lr,rng=rng)
        event('KL_START',json.dumps(start,separators=(',',':')))
        hook=Observer()
        with hook.observe():
            learn(self,**kw)
        finish()
        v=hook.data()
        assert v.shape==(UPDATES*20,len(FIELDS))
        out=folder/f'minibatches-{seed}.pt'
        with out.open('xb') as f:
            torch.save(dict(start=start,values=v,fields=FIELDS),f)
        event('KL_DONE',seed,digest(out))
    gym.make=create
    OnPolicyRunner.learn=traced
    args=['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',*sys.argv[1:],
          'agent.algorithm.entropy_coef=0.0']
    raise SystemExit(run_train_cli(args))


if __name__=='__main__':
    if sys.argv[1] in ('check','prepare'):
        assert len(sys.argv)==4
        p,folder,lr=prepare(Path(sys.argv[2]),int(sys.argv[3]),sys.argv[1]=='prepare')
        print(p,folder,lr,LINEAGE)
    else:
        launch()
