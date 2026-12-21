"""Combined reset and 8-step branching, measured on a fixed number of original starts."""
from pathlib import Path
import json
import sys
import torch
from matched import sha
from state_risk import load
from target_calibration import one,PER_TASK
from target_calibration_report import check,compare
from adaptive_reset import high_risk


def run(clone,actor,net,step,cool,folder,cfg,cap,digest):
    assert folder.name in ('comboCalibration53','comboRepeat53')
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    assert cfg['factor']==.9 and cfg['horizon']==375 and cfg['n']==2560
    cfg={k:v for k,v in cfg.items() if k not in ('warmup','ticks','copies','fresh','sensitivity_slots')}
    cfg.update(per_task=PER_TASK,source_sampler='test_distribution',draw_seed=cfg['seed']+27000,
               coin_seed=cfg['seed']+28000,actor_seed=cfg['seed']+24000)
    prior=load(folder.parent/'calibration53/control.pt')
    assert cfg==prior['cfg'] and torch.equal(clone.acc.state_cell_indices.cpu(),prior['cells'])
    run_seed=cfg['seed']
    if folder.name=='comboRepeat53':
        run_seed+=100000
        cfg.update(reference_cohort=sha(folder.parent/'calibration53/control.pt'),run_seed=run_seed,
                   draw_seed=run_seed+27000,coin_seed=run_seed+28000,actor_seed=run_seed+24000)
        repeat=load(folder.parent/'calibrationRepeat53/control.pt')
        assert cfg==repeat['cfg'] and torch.equal(prior['cells'],repeat['cells'])
    reference=load(folder.parent/'rank53/rank.pt')
    assert torch.equal(prior['cells'],reference['cells']) and reference['cfg']['score_sha']['equal']==digest
    high=reference['catalog']['high']['equal'].to(clone.env.device)
    del reference
    path=folder/'combo.pt'
    if path.exists():
        raise FileExistsError(path)
    cool()
    data=one(clone,actor,net,step,cool,run_seed,'combo',high,cap,cfg['horizon'],PER_TASK)
    with path.open('xb') as f:
        torch.save(dict(cfg=cfg,mode='combo',period=8,mix=1/9,score_sha=digest,cells=prior['cells'],
                        high=high.cpu(),**data),f)
    print('COMBO_CALIBRATED',data['ticks'],data['total'],data['events'],data['copies'],flush=True)


def report(folder):
    path=folder/'combo.pt'
    repeat=folder.name=='comboRepeat53'
    origin=folder.parent/('calibrationRepeat53' if repeat else 'calibration53')/'control.pt'
    ranks=folder.parent/'rank53/rank.pt'
    control=load(origin)
    arm=load(path)
    reference=load(ranks)
    assert arm['mode']=='combo' and arm['period']==8 and arm['mix']==1/9
    assert arm['score_sha']==reference['cfg']['score_sha']['equal']==sha(folder.parents[1]/'rollouts/StableEqual20.pt')
    assert control['cfg']==arm['cfg'] and torch.equal(control['cells'],arm['cells'])
    if repeat:
        original=load(folder.parent/'comboCalibration53/combo.pt')
        cfg=original['cfg']
        seed=cfg['seed']+100000
        assert arm['cfg']==dict(cfg,reference_cohort=sha(folder.parent/'calibration53/control.pt'),
                               run_seed=seed,draw_seed=seed+27000,coin_seed=seed+28000,actor_seed=seed+24000)
        for k in ('cells','high','p','q'):
            assert torch.equal(original[k],arm[k])
        assert not torch.equal(original['issued'][:1024],arm['issued'][:1024])
    assert torch.equal(arm['cells'],reference['cells'])
    _,high=high_risk(arm['cells'],reference['catalog']['scores']['equal'])
    torch.testing.assert_close(high,arm['high'])
    assert torch.equal(reference['catalog']['high']['equal'],arm['high'])
    # Report the equal-episode support on both cohorts without changing ordinary p.
    ref,y,_,ids,safety=check(dict(control,high=arm['high']),by_cause=True)
    x,z,_,ix,unsafe=check(arm,by_cause=True)
    assert (ids==ix).all()
    pairs=arm['pairs'].numpy()
    diff=compare(y,z,pairs,ids)
    diff['safety']=compare(safety,unsafe,pairs,ids)
    diff['timeout']=compare(y-safety,z-unsafe,pairs,ids)
    return dict(config=arm['cfg'],period=8,mix=1/9,score=arm['score_sha'],
                hashes=dict(control=sha(origin),combo=sha(path),ranks=sha(ranks)),
                control=ref,combo=x,combo_minus_control=diff)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
