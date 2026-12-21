"""Four fixed new reset/actor streams on a common device, with balanced run order."""
from pathlib import Path
import json
import numpy as np
import torch
import sys
from matched import sha
from state_risk import load
from target_calibration import one,PER_TASK
from target_calibration_report import check

OFFSETS=(200000,400000,500000,600000)


def design(base):
    for i,offset in enumerate(OFFSETS):
        seed=base['seed']+offset
        cfg=dict(base,run_seed=seed,draw_seed=seed+27000,coin_seed=seed+28000,actor_seed=seed+24000)
        yield cfg,(('control','combo') if i in (0,3) else ('combo','control'))


def run(clone,actor,net,step,cool,folder,cfg,cap,digest):
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    prior=load(folder.parent/'comboCalibration53/combo.pt')
    for key in ('n','horizon','factor','sha','reference_panel','tasks','seed','flags','classifier'):
        assert cfg[key]==prior['cfg'][key]
    assert torch.equal(clone.acc.state_cell_indices.cpu(),prior['cells']) and digest==prior['score_sha']
    high=prior['high'].to(clone.env.device)
    for c,order in design(prior['cfg']):
        seed=c['run_seed']
        for mode in order:
            path=folder/f'{mode}-{seed}.pt'
            if path.exists():
                data=load(path)
                assert c==data['cfg'] and data['score_sha']==digest and data['mode']==mode
            else:
                print('FRESH_START',seed,mode,flush=True)
                cool()
                raw=one(clone,actor,net,step,cool,seed,mode,high,cap,cfg['horizon'],PER_TASK,
                        diagnostic='joint' if mode=='combo' else None)
                data=dict(cfg=c,mode=mode,high=prior['high'],cells=prior['cells'],score_sha=digest,
                          **raw)
                with path.open('xb') as f:
                    torch.save(data,f)
            summary=check(data)[0]
            r=summary['by_task'][4]['failure_weights']
            print('FRESH_OK',seed,mode,'RJ45',r['safety']['mass'],r['timeout']['mass'],
                  'FIVE',summary['overall']['failure_weights']['timeout']['mass'],flush=True)
    print('FRESH_DONE',flush=True)


def analyze(diff):
    z=np.array(diff,dtype=np.float64)
    assert len(z)==4 and np.isfinite(z).all()
    # Two-sided 95% t interval with 3 df across independent stream differences.
    mean=z.mean(axis=0)
    margin=3.182446305*z.std(axis=0,ddof=1)/2
    return dict(values_pp=z.tolist(),mean_pp=mean.tolist(),low_pp=(mean-margin).tolist(),
                high_pp=(mean+margin).tolist())


def report(folder):
    prior=load(folder.parent/'comboCalibration53/combo.pt')
    assert prior['score_sha']==sha(folder.parents[1]/'rollouts/StableEqual20.pt')
    from roulette_balance import reference,compare_pairs,summary as balance
    proxy,tags,score=reference(folder.parent)
    batches=[]
    rows=[]
    contrast={k:[] for k in ('any','safety','timeout')}
    for cfg,order in design(prior['cfg']):
        seed=cfg['run_seed']
        row=dict(seed=seed,order=list(order))
        for mode in order:
            path=folder/f'{mode}-{seed}.pt'
            data=load(path)
            assert data['cfg']==cfg and data['score_sha']==prior['score_sha'] and data['mode']==mode
            assert torch.equal(data['high'],prior['high']) and torch.equal(data['cells'],prior['cells'])
            summary,_,_,ix=check(data)
            if mode=='combo':
                batches.append(compare_pairs(data,tags,score))
            if mode==order[0]:
                index=ix
            else:
                assert np.array_equal(ix,index)
            groups=[summary['overall'],*summary['by_task']]
            row[mode]=dict(sha=sha(path),signature=summary['initial_digest'],steps=summary['steps'],
                           copies=summary['copies'],mean_mass=groups[0]['mean_terminal_mass'],
                           weighted={k:[r['failure_weights'][k]['mass'] for r in groups] for k in contrast},
                           raw={k:[r['failure_weights'][k]['events'] for r in groups] for k in contrast})
        for key,values in contrast.items():
            delta=np.subtract(row['combo']['weighted'][key],row['control']['weighted'][key])
            values.append(100*delta/(PER_TASK*np.array([5,1,1,1,1,1])))
        rows.append(row)
    proxy.update(combined=balance(batches),by_stream=[balance([x]) for x in batches])
    return dict(roulette=proxy,starts_per_arm=PER_TASK*5*len(rows),policy=prior['cfg']['sha'],model=prior['score_sha'],
                columns=['five_task_macro',*prior['cfg']['tasks']],streams=rows,
                combo_minus_control={k:analyze(v) for k,v in contrast.items()})


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
