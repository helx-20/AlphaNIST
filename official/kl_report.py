"""Replay and summarize the 55k and 58k short optimizer measurements."""
from ast import literal_eval
import json
from pathlib import Path
import sys

import numpy as np
import torch

from kl_restart import UPDATES,POINTS,TRAIN,LINEAGE,entry
from kl_trace import FIELDS,measured
from light_report import checkpoint
from state_risk import digest,load
from update_spacing import LOW,NEAR


def summary(d,index):
    """Global KL controls learning rate. Counts are pooled over both equal-size ranks."""
    kl=d['global_kl'][0,index].float()
    before=d['before'][0,index]
    after=d['after'][0,index]
    high=kl>.02
    low=(kl>0.)&(kl<.005)
    near=before<=NEAR
    def total(key):
        return int(d[key][:,index].sum())
    def avg(key):
        return float(d[key][:,index].mean())
    n=total('n')
    below,above,lo,hi=[total(k) for k in ('below','above','clipped_low','clipped_high')]
    assert 0<=lo<=below and 0<=hi<=above and below+above<=n and n>0
    return dict(minibatches=len(kl),transitions=n,
        kl_mean=float(kl.double().mean()),kl_p50=float(np.median(kl.numpy())),kl_p95=float(np.quantile(kl.double().numpy(),.95)),
        kl_max=float(kl.max()),request_up=int(low.sum()),request_down=int(high.sum()),
        before_near_floor=int(near.sum()),after_near_floor=int((after<=NEAR).sum()),
        after_exact_floor=int((after==LOW).sum()),request_down_near_floor=int((near&high).sum()),
        request_down_exact_floor=int(((before==LOW)&high).sum()),
        limited_by_floor=int(((before/1.5<1.e-5)&high).sum()),
        below=below,above=above,clipped_below=lo,clipped_above=hi,
        outside=(below+above)/n,clipped=(lo+hi)/n,arm_mean_kl=avg('arm_shift'),
        wrist_mean_kl=avg('wrist_shift'),gripper_mean_kl=avg('grip_shift'),
        std_kl=avg('scale_kl'),arm_rms=avg('arm_rms2')**.5)


def windows(d,k):
    def select(i,j):
        return summary(d,slice(i*20,j*20))
    assert k==UPDATES and d['global_kl'].shape==(2,20*k)
    out=select(0,k)
    epochs=[summary(d,torch.arange(k*20)%20//4==i) for i in range(5)]
    blocks=[select(i,i+10) for i in range(0,k,10)]
    for rows in (epochs,blocks):
        for name,v in out.items():
            if type(v) is int:
                assert sum(r[name] for r in rows)==v
    assert out['transitions']==2*4096*32*UPDATES*5
    return dict(all=out,after_first_ten=select(10,k),by_epoch=epochs,per_ten=blocks)


def read(root,at):
    trial,source,model,rate,folder=entry(root,at)
    file=Path(f'KL56-{at}.log')
    lines=file.read_text().splitlines()
    def records(tag):
        return [s[len(tag)+1:] for s in lines if s.startswith(tag+' ')]
    assert not any(records(s) for s in ('SEARCH_START','SOLVER_FAULT','SPLIT_TOTAL','BRANCH_CAUSE'))
    assert len(records('FIVE_OFFICIAL'))==2
    assert sorted(records('PPO_REDUCTION'))==[f'{i} loss rollout' for i in (68,69)]
    assert records('CONTINUE')==[f'{model} next {at+1} lr {rate} fresh reset statistics']*2
    starts=sorted(map(json.loads,records('KL_START')),key=lambda r:r['seed'])
    assert len(starts)==2 and starts[0]['rng']!=starts[1]['rng']
    files=[]
    paths=[]
    done=[]
    for start,rank in zip(starts,source['ranks'],strict=True):
        assert start['at']==at and start['sha']==POINTS[at] and start['lr']==rate
        for name in ('seed','material','initial','bank'):
            assert start[name]==rank[name]
        seed=start['seed']
        trace=folder/f'minibatches-{seed}.pt'
        table=load(trace)
        assert table['start']==start and tuple(table['fields'])==FIELDS
        assert table['values'].dtype==torch.float64
        paths.append(table['values'])
        done.append(f'{seed} {digest(trace)}')
        ledger=folder/f'control-{seed}.pt'
        values=load(ledger)
        prev=load(trial.folder(root/'target20')/ledger.name)
        assert values['ticks']==UPDATES*32 and values['mode']=='control'
        for k in ('bank','seed','material','initial'):
            assert values[k]==prev[k]==start[k]
        for k in ('p','q','first'):
            assert torch.equal(values[k],prev[k])
        assert torch.equal(values['p'],values['q'])
        assert values['draw_summary']['min_w']==values['draw_summary']['max_w']==1.
        assert int(values['slots']['counts'][:,:,0].sum())==UPDATES*32*4096
        files.append(dict(trace=digest(trace),ledger=digest(ledger)))
    assert sorted(records('KL_DONE'))==done
    x=torch.stack(paths)
    assert x.shape==(2,UPDATES*20,len(FIELDS))
    d=measured(x)
    assert (d['n']==32768).all() and d['before'][0,0]==rate
    audit=records('AUDIT')
    assert len(audit)==UPDATES
    for i,line in enumerate(audit):
        tick,rest=line.split(' ',1)
        counts,lr=rest.split(' lr ')
        assert literal_eval(counts)[0]==0 and int(tick)==(i+1)*32
        assert float(lr)==float(d['before'][0,20*i])
    assert records('TRAIN_END')==[audit[-1].split(' lr ')[0]]
    checked,=records('VERIFIED')
    path,cut,watermark=checked.split()
    assert int(cut)==UPDATES*32 and int(cut)<=int(watermark)<=int(cut)+351
    final=checkpoint(Path(path),at-53000+UPDATES,0.)
    assert all(g['lr']==float(d['after'][0,-1]) for g in load(Path(path))['optimizer_state_dict']['param_groups'])
    return dict(log=digest(file),starts=starts,files=files,model=final['sha'],**windows(d,UPDATES))


def run(root):
    a=read(root,55000)
    b=read(root,58000)
    for m,n in zip(a['starts'],b['starts'],strict=True):
        for k in ('bank','seed','initial','material','rng'):
            assert m[k]==n[k]
    assert a['model']!=b['model'] and a['log']!=b['log']
    return dict(training=TRAIN,catalog_lock=LINEAGE,updates=UPDATES,steps=UPDATES*8192*32,
                epochs=5,batches=4,early=a,late=b)


if __name__=='__main__':
    assert len(sys.argv) in (2,3)
    root=Path(sys.argv[1])
    print(json.dumps(run(root) if len(sys.argv)==2 else read(root,int(sys.argv[2])),allow_nan=False,indent=2))
