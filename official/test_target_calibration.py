"""Fixed-cohort calibration with live cloning, staggered terminations and a mock CPU environment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import torch
from target_calibration import MODES,one
from target_calibration_report import check,run,repeat_check
from matched import sha
from adaptive_reset import high_risk


def test(folder):
    n=640
    ids=torch.arange(n)
    cells=ids%5
    z=torch.zeros(n)
    monitor=Obj(success_size=z.clone(),success_rate=z.clone(),success_pointer=z.clone(),_outcome_buf=z.clone())
    def assign(*,env_ids,state_ids):
        acc.sampled_slots[env_ids]=state_ids[env_ids]
        acc.sampled_cells[env_ids]=cells[state_ids[env_ids]]
        return acc.sampled_slots
    sampler=Obj(reset=assign,reseed=lambda seed:None,episode_counts=Obj(torch=z.clone()))
    acc=Obj(_sampler=sampler,success_monitor=monitor,monitor_success_rate=monitor.success_rate,
            sampled_slots=ids.clone(),state_cell_indices=cells,sampled_cells=cells.clone(),state_tag_names=['test'])
    age=torch.zeros_like(ids)
    obs={'perception':torch.zeros(1).expand(n,2304),'policy':torch.zeros(n,1)}
    def reset():
        sampler.reset(env_ids=ids)
        age.zero_()
        obs['policy'].zero_()
        return obs,{}
    def copy(s,d,o):
        age[d]=age[s]
        acc.sampled_slots[d]=acc.sampled_slots[s]
        acc.sampled_cells[d]=acc.sampled_cells[s]
        o['policy'][d]=o['policy'][s]
    env=Obj(num_envs=n,device='cpu',reset=reset)
    clone=Obj(env=env,lanes=ids,acc=acc,raw=Obj(episode_length_buf=age),
              orig_mu=z,mu=z,orig_friction=z,friction=z,restore=lambda _:None,copy=copy)
    def actor(obs,**kw):
        return torch.rand(n,8)
    def net(x):
        return torch.cat((z[:,None],x[:,:1]),1)
    def step(env,a):
        age.add_(1)
        done=(a[:,0]<.024)|(age>=375)
        fail=done & (a[:,1]<.1)
        flags=torch.zeros((n,6),dtype=torch.bool)
        flags[:,2]=fail
        flags[:,4]=done & ~fail
        age[done]=0
        sampler.reset(env_ids=ids[done])
        obs['policy'][:,0].copy_(a[:,1])
        return obs,done,flags
    model=folder/'rollouts/StableCause20.pt'
    model.parent.mkdir()
    model.write_bytes(b'CPU test model')
    folder=folder/'balanced20/calibration53'
    folder.mkdir(parents=True)
    k=2048
    cfg=dict(n=n,seed=511500,tasks=list('abcde'),factor=.9,horizon=375,per_task=k,classifier='binary')
    _,high=high_risk(cells,ids.float())
    for mode in MODES:
        record=one(clone,actor,net,step,lambda:None,cfg['seed'],mode,high,torch.ones(7)*.99,375,k)
        score_sha=sha(model) if mode=='tree' else 'binary' if mode=='guided' else None
        data=dict(cfg=cfg,mode=mode,cells=cells,score_sha=score_sha,high=high,**record)
        torch.save(data,folder/f'{mode}.pt')
        check(data)
        # A corrupted weight or a lost terminal must invalidate the cohort.
        data['observations'][0,3]+=.125
        try:
            check(data)
        except AssertionError:
            pass
        else:
            raise AssertionError('Corrupt cohort accepted')
    joint=one(clone,actor,net,step,lambda:None,cfg['seed'],'combo',high,torch.ones(7)*.99,375,k)
    combined=dict(cfg=cfg,mode='combo',cells=cells,high=high,**joint)
    row=check(combined)[0]['overall']
    assert row['roulette_survivors']>0 and row['dropped']>0
    assert .16<row['high_start_share']<.24 and .08<row['high_weighted_start']<.12
    assert .96<row['mean_terminal_mass']<1.04
    from isolate_timeout import MODES as isolations
    clone.raw.scene=Obj(write_data_to_sim=lambda:None)
    clone.raw.sim=Obj(forward=lambda:None)
    test_draw=None
    for case,tag in isolations.items():
        out=one(clone,actor,net,step,lambda:None,cfg['seed'],tag,high,torch.ones(7)*.99,375,k,
                diagnostic=case)
        check(dict(cfg=cfg,mode=tag,cells=cells,high=high,diagnostic=case,**out))
        if case=='reset':
            test_draw=out['observations']
        if case in ('forward','self'):
            assert torch.equal(out['observations'],test_draw)
        if case=='joint':
            assert torch.equal(out['observations'],joint['observations'])
    combined['observations'][0,3]*=2
    try:
        check(combined)
    except AssertionError:
        pass
    else:
        raise AssertionError('Broken joint weight accepted')
    r=run(folder)
    assert r['arms']['control']['overall']['leaves']==k*5
    assert r['arms']['tree']['overall']['dropped']>0
    assert r['arms']['tree']['overall']['branched']>0
    assert r['arms']['guided']['overall']['relative_start_ess']<.6
    assert r['arms']['guided']['overall']['roulette_survivors']==0
    assert r['arms']['guided']['overall']['weight_two']>0
    assert r['arms']['tree']['overall']['roulette_survivors']>0
    for row in r['differences'].values():
        assert row['safety']['failure_difference_pp']==row['failure_difference_pp']
        assert row['timeout']['failure_difference_pp']==0
    repeat=folder.with_name('calibrationRepeat53')
    repeat.mkdir()
    seed=cfg['seed']+100000
    reference=sha(folder/'control.pt')
    other=dict(cfg,run_seed=seed,reference_cohort=reference,draw_seed=seed+27000,
               coin_seed=seed+28000,actor_seed=seed+24000)
    for mode in ('control','guided'):
        source=torch.load(folder/f'{mode}.pt',weights_only=True)
        trace=one(clone,actor,net,step,lambda:None,seed,mode,high,torch.ones(7)*.99,375,k)
        trial=dict(cfg=other,mode=mode,cells=cells,score_sha=source['score_sha'],high=high,**trace)
        torch.save(trial,repeat/f'{mode}.pt')
        try:
            repeat_check(source,dict(trial,issued=source['issued']),reference)
        except AssertionError:
            pass
        else:
            raise RuntimeError('reused draw accepted')
    report=run(repeat)
    assert list(report['arms'])==['control','guided']
    for a in r['arms'].values():
        assert abs(a['overall']['estimated_failure']-.1)<.03


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as d:
        test(Path(d))
    print('PASS')
