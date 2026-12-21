"""Separate reset allocation, global refresh, self-restoration and actual copying."""
from pathlib import Path
import torch
from matched import sha
from state_risk import load
from target_calibration import one,PER_TASK
from target_calibration_report import check

MODES={'reset':'guided','forward':'guided','self':'guided','branch':'tree','joint':'combo'}


def run(clone,actor,net,step,cool,folder,cfg,cap,digest):
    assert folder.name=='isolate53' and cfg['matching_material_rows']==cfg['reference_rows']>0
    assert cfg['n']==2560 and cfg['horizon']==375 and cfg['factor']==.9
    refs=['comboRepeat53','comboCalibration53']
    prior=load(folder.parent/refs[0]/'combo.pt')
    high=prior['high'].to(clone.env.device)
    assert torch.equal(clone.acc.state_cell_indices.cpu(),prior['cells'])
    assert prior['score_sha']==digest and prior['cfg']['sha']==cfg['sha']
    assert cfg['reference_panel']==prior['cfg']['reference_panel']
    for intervention in MODES:
        for cohort in refs:
            ref=load(folder.parent/cohort/'combo.pt')
            assert torch.equal(ref['high'],prior['high']) and ref['score_sha']==digest
            seed=ref['cfg'].get('run_seed',cfg['seed'])
            mode=MODES[intervention]
            path=folder/f'{intervention}-{seed}.pt'
            if path.exists():
                data=load(path)
                assert data['cfg']==ref['cfg'] and data['diagnostic']==intervention
            else:
                print('ISOLATE_START',intervention,seed,flush=True)
                cool()
                raw=one(clone,actor,net,step,cool,seed,mode,high,cap,cfg['horizon'],PER_TASK,
                        diagnostic=intervention)
                if intervention!='branch':
                    assert torch.equal(raw['issued'],ref['issued'])
                data=dict(cfg=ref['cfg'],cells=prior['cells'],mode=mode,high=prior['high'],
                          score_sha=digest,diagnostic=intervention,reference=sha(folder.parent/cohort/'combo.pt'),
                          **raw)
                with path.open('xb') as f:
                    torch.save(data,f)
            z=check(data)[0]
            r=z['by_task'][4]['failure_weights']
            print('ISOLATE_OK',intervention,seed,'RJ45',r['safety']['mass'],r['timeout']['mass'],
                  'FIVE',z['overall']['failure_weights']['timeout']['mass'],flush=True)
    print('ISOLATE_DONE',flush=True)
