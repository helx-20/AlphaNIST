"""Start a continuation at the official 54k endpoint and log the first step.

No hook on the sampler, model, optimizer, reward or random-number generators.
The read-only step wrapper runs once, after the runner sets episode ages.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy

import torch

from five_banks import BANKS,OFFICIAL
from run_event import event
from state_risk import check_disjoint,digest,load

START_LR=5.0625003495952114e-5
EXCLUDE=('NIST_LIGHT','NIST_TARGET_DIR','NIST_RJ40','NIST_WARM_CHECK','NIST_RISK_PREFIX',
         'NIST_RISK_MODE','NIST_PPO_REDUCTION','NIST_SEARCH','NIST_COMBINED','NIST_HALF',
         'NIST_BRANCH_CAUSE','NIST_SPLIT_AUDIT','NIST_CONTROL_PROBE_MODEL','NIST_EXTEND_LOCK',
         'NIST_LIGHT_OFFSET')


def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def describe(slots,cells,which,ages,size,rates):
    slots,cells,which,ages,size,rates=[x.detach().cpu().clone() for x in (slots,cells,which,ages,size,rates)]
    assert slots.shape==which.shape==ages.shape==(4096,)
    assert cells.shape==size.shape==rates.shape==(8192,)
    assert int(cells.min())==0 and int(cells.max())==34
    assert int(slots.min())>=0 and int(slots.max())<len(cells) and torch.equal(cells[slots.long()],which)
    assert int(ages.min())>=0 and int(ages.max())<350
    # A fresh simulator has no completed episodes in the success monitor.
    assert not size.any() and not torch.isinf(rates).any()
    finite=rates[torch.isfinite(rates)]
    def bytask(t):
        return torch.bincount(t.long()%5,minlength=5).tolist()
    return dict(slots=fingerprint(slots),age=fingerprint(ages),first=bytask(which),
                catalog=bytask(cells),distinct=int(slots.unique().numel()),
                min_age=int(ages.min()),max_age=int(ages.max()),nonzero=int((ages>0).sum()),
                completed=int(size.sum()),missing=int(len(rates)-len(finite)),
                rates=[float(finite.min()),float(finite.max())] if len(finite) else None)


def check_parent(alg):
    steps=[int(s['step']) for s in alg.optimizer.state.values()]
    assert steps==[1080020]*45
    assert alg.learning_rate==START_LR and all(g['lr']==START_LR for g in alg.optimizer.param_groups)
    assert int(alg.actor.obs_normalizer.count)==int(alg.critic.obs_normalizer.count)==8650883072
    assert (alg.gamma,alg.lam,alg.entropy_coef,alg.desired_kl)==(.995,.9,.006,.01)
    assert alg.num_learning_epochs==5 and alg.num_mini_batches==4 and alg.storage.num_transitions_per_env==32


def wrap_step(env,before):
    step=env.step
    def first(action):
        env.step=step
        before()
        return step(action)
    env.step=first


def observe(runner,factor,folder):
    from isaaclab_tasks.contrib.nist.utils.variant_sampling import BalancedVariantScore
    from rsl_rl.algorithms import PPO
    env=runner.env
    raw=env.unwrapped
    seed=int(raw.cfg.seed)
    assert factor==0 and runner.is_distributed and env.num_envs==4096 and env.max_episode_length==350
    assert seed in (68,69,978,979) and runner.current_learning_iteration==54001
    assert not raw.cfg.is_finite_horizon and type(runner.alg) is PPO
    check_parent(runner.alg)
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    sampler=acc._sampler
    score,=sampler._scores
    assert type(score) is BalancedVariantScore and (score.cfg.num_variants,score.cfg.num_labels)==(5,7)
    assert sampler.cfg.uniform_weight==0 and sampler._group_size==8192 and score.cfg.weight>0
    for field in ('target_training','split_net','episode_ratio','risk_support'):
        assert not hasattr(acc,field)
    bank=dict(info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets),
              cells=acc.state_cell_indices.detach().cpu().clone(),state=acc.state_data.detach().cpu().clone())
    for table,stamp in BANKS.items():
        p=folder.parent.parent/'fiveBanks'/str(table)/'bank.pt'
        assert digest(p)==stamp
        check_disjoint(bank,load(p))
    file=folder/f'catalog-{seed}.pt'
    with file.open('xb') as f:
        torch.save(bank,f)
    bank_sha=digest(file)
    event('SAMPLER',seed,type(score).__name__,score.cfg.num_variants,score.cfg.num_labels)
    def before():
        rec=describe(acc.sampled_slots,acc.state_cell_indices,acc.sampled_cells,
                     raw.episode_length_buf,acc.success_monitor.success_size,acc.monitor_success_rate)
        assert rec['nonzero']>0
        rec.update(seed=seed,bank=bank_sha,lr=runner.alg.learning_rate,
                   adam=1080020,observations=8650883072,model=OFFICIAL)
        event('ADAPTIVE_FIRST',json.dumps(rec,separators=(',',':'),allow_nan=False))
    wrap_step(env,before)


def main():
    assert not any(os.environ.get(name) for name in EXCLUDE)
    assert os.environ['NIST_REWARD']=='five-official' and float(os.environ['NIST_CAP'])==0
    assert digest(Path(os.environ['NIST_CONTINUE']))==OFFICIAL
    folder=Path(os.environ['NIST_ADAPTIVE_RECORDS'])
    assert folder.parent.name=='adaptive58' and folder.is_dir()
    import warp as wp
    wp.config.enable_backward=False
    import commit_guard
    install=commit_guard.install
    def audited(runner,factor):
        finish=install(runner,factor)
        observe(runner,factor,folder)
        return finish
    commit_guard.install=audited
    runpy.run_path(str(Path(__file__).with_name('train.py')),run_name='__main__')


if __name__=='__main__':
    main()
