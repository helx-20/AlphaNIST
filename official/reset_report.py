"""Matched-seed diagnostics for 3 reset proposals on the same frozen policy."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from five import TASKS
from reset_trial import MODES, distributions, draw_reset
from state_risk import load, digest

PHYSICAL=(6,14,13,8,19)


def audit(row,cells,q,sha):
    mode=row['mode']
    assert row['factor']==.9 and row['sha']==sha
    assert row['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
    slots=draw_reset(cells,q[mode],row['seed'],512)
    assert slots.tolist()==row['attempted_slots']
    lanes=torch.tensor(row['lane'],dtype=torch.long)
    assert len(lanes)==2560-row['excluded'] and lanes.unique().numel()==len(lanes)
    assert ((lanes>=0)&(lanes<2560)).all()
    idx=slots[lanes]
    assert idx.tolist()==row['slots'] and (cells[idx]//5).tolist()==row['tag']
    assert torch.equal(cells[idx]%5,lanes//512)
    assert torch.tensor(PHYSICAL)[lanes//512].tolist()==row['task']
    iw=(q['uniform']/q[mode])[idx].numpy()
    np.testing.assert_allclose(iw,row['iw'],rtol=1e-10,atol=0)
    flags=np.asarray(row['outcome'],bool)
    assert flags.shape==(len(lanes),5) and flags.any(1).all()
    fail=flags[:,:3].any(1) | ~flags[:,3]
    lengths=np.asarray(row['length'])
    assert lengths.shape==(len(lanes),) and ((lengths>=1)&(lengths<=375)).all()
    result=[]
    for task,charged in enumerate(row['charged_steps']):
        keep=(lanes.numpy()//512==task)
        y,w=fail[keep],iw[keep]
        valid_steps=lengths[keep].sum()
        excluded=512-len(y)
        assert valid_steps+excluded<=charged<=valid_steps+375*excluded
        result.append([len(y),y.sum(),valid_steps,charged,w.sum(),w@w,w@y,512])
    assert len(result)==5
    return np.array(result)


def summarize(rows):
    valid,fail,steps,charged,s,s2,wfail,attempts=rows.sum(0)
    assert 0<valid<=attempts and steps>0 and s>0
    return dict(valid=int(valid),excluded=int(attempts-valid),failed=int(fail),
                valid_steps=int(steps),charged_steps=int(charged),sim_steps=int(375*attempts),
                failure_rate=fail/valid,per10k_valid=1e4*fail/steps,per10k_charged=1e4*fail/charged,
                per10k_sim=1e4*fail/(375*attempts),iw_mean=s/valid,iw_ess=s*s/s2,
                iw_failure_rate=wfail/s,iw_failure_per_attempt=wfail/attempts)


def compare(cube):
    # Same seed draws for all modes. Only eight independent seed blocks per bank.
    indices=np.random.default_rng(731).integers(0,8,(10000,8))
    result={}
    for name,rows in [('all',cube.sum(2))]+[(task,cube[:,:,j]) for j,task in enumerate(TASKS)]:
        stats={}
        for mode,r in zip(MODES,rows,strict=True):
            metrics=summarize(r)
            samples=r[indices].sum(1)
            raw=samples[:,1]
            rate=1e4*raw/samples[:,3]
            iw=samples[:,6]/samples[:,4]
            if mode=='uniform':
                reference=raw,rate,iw
            else:
                for label,a,b in zip(('failed','per10k_charged','iw_failure_rate'),
                                     (raw,rate,iw),reference,strict=True):
                    metrics[label+'_diff']=metrics[label]-stats['uniform'][label]
                    metrics[label+'_diff_seed_interval']=np.quantile(a-b,[.025,.975]).tolist()
            stats[mode]=metrics
        result[name]=stats
    return result


def main(folder,model,risk):
    torch.set_num_threads(2)
    data=json.loads((folder/'results.json').read_text())
    prop=data['proposal']
    assert data['bank']==digest(folder/'bank.pt') and data['horizon_steps']==375
    assert prop['risk_sha']==digest(risk)
    sha=digest(model)
    assert load(risk)['summary']['sha']==sha
    cells=load(folder/'bank.pt')['cells'].long()
    assert cells.tolist()==prop['cells']
    q=distributions(cells,torch.tensor(prop['scores'],dtype=torch.float32))
    for mode in MODES:
        np.testing.assert_allclose(q[mode].numpy(),prop['q'][mode],rtol=1e-10,atol=0)
    rows={(r['mode'],r['seed']):r for r in data['trials']}
    assert len(rows)==len(data['trials'])==24
    seeds=sorted({k[1] for k in rows})
    assert len(seeds)==8
    cube=np.array([[audit(rows[mode,k],cells,q,sha) for k in seeds] for mode in MODES])
    return dict(model=sha,risk=prop['risk_sha'],bank=data['bank'],seeds=seeds,
                failed_by_seed=cube[:,:,:,1].sum(2).astype(int).tolist(),
                modes=MODES,summary=compare(cube))


if __name__=='__main__':
    print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
