"""Score two within-parent three-arm comparisons on identical evaluation slots."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from finish_lock import TRIALS,ORIGINS,spec,source
from finish_release import inspect,location
from finish_state import doc
from five_banks import BANKS
from fixed_five import verify
from grow_suite import matched
from grow_transfer import lookup
from long_panel import indicators
from score_bands import sample
from state_risk import digest

ORDER=tuple(m+'65' for m in TRIALS)
PAIRS=('reset','split','total')
OUTCOMES=('clean','safety','timeout')
PRIMARY=tuple(f'{m}_{k}' for m in ORIGINS for k in PAIRS[:2])


def binding(root,name):
    assert name in ORDER
    key=name[:-2]
    path,r=inspect(location(root,key),key)
    entry=doc()[0][key]
    assert r['age']==65000 and r['source']==source(key)
    assert r['table']==entry['table'] and r['classifier']==entry['model']
    assert spec(key,1000)==(r['stem'],r['arm'])
    assert path.name=='model_65000.pt'
    return path,r


def job(root,host,name,seed):
    assert host=='original' and name in ORDER and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,m=binding(root,name)
    return folder,path,m['sha'],m['log'],BANKS[seed]


def check_group(group):
    a,b,c=group
    for field in ('code','start','source','anchors','classifier','risk','age'):
        assert a[field]==b[field]==c[field]
    assert [x['arm'] for x in group]==['control','control','tree']
    for field in ('table','ratio','first','initial'):
        assert a[field]!=b[field]==c[field]
    for rank in range(2):
        assert a['first'][rank][0]==b['first'][rank][0]
    assert len({x['sha'] for x in group})==3


def effects(panel,slots,reps=5000):
    assert set(panel)==set(ORDER) and slots.shape[:2]==(5,5)
    counts={}
    raw=[]
    for m in ORDER:
        y,t=panel[m]
        assert y.shape==t.shape==slots.shape
        r=indicators(y,t)
        counts[m]={k:int(v.sum()) for k,v in r.items()}
        raw.append(np.stack([r[k] for k in OUTCOMES],-1).astype(np.int8))
    # table, task, lane, parent, condition, measure
    values=np.stack(raw,-2).reshape(*slots.shape,2,3,3)
    diff=(values[...,[1,2,2],:]-values[...,[0,1,0],:])*np.array([1,-1,-1],np.int8)
    assert np.array_equal(diff[...,0],diff[...,1]+diff[...,2])
    assert np.array_equal(diff[...,2,:],diff[...,0,:]+diff[...,1,:])
    draws=100*sample(diff.reshape(*slots.shape,-1),slots,reps).reshape(reps,2,3,3)
    assert np.allclose(draws[...,2,:],draws[...,0,:]+draws[...,1,:],atol=1.e-10,rtol=0)
    assert np.allclose(draws[...,0],draws[...,1]+draws[...,2],atol=1.e-10,rtol=0)
    point=100*diff.mean(axis=(0,1,2))
    width=float(np.quantile(np.abs(draws[:,:,:2,0]-point[:,:2,0]).max((1,2)),.95))
    result={}
    # Means and their intervals use the same joint draws for all six models.
    data=np.concatenate((diff,diff.mean(3,keepdims=True)),axis=3)
    boot=np.concatenate((draws,draws.mean(1,keepdims=True)),axis=1)
    for i,origin in enumerate((*ORIGINS,'mean')):
        for j,contrast in enumerate(PAIRS):
            k=origin+'_'+contrast
            record={}
            for h,outcome in enumerate(OUTCOMES):
                v=data[...,i,j,h]
                n=float(v.sum())
                pp=float(v.mean()*100)
                row=dict(net=n,pp=pp,by_task=v.sum((0,2)).tolist(),by_bank=v.sum((1,2)).tolist(),
                         interval=np.quantile(boot[:,i,j,h],[.025,.975]).tolist())
                if i<2:
                    a,b=[(1,0),(2,1),(2,0)][j]
                    names=ORDER[3*i:3*i+3]
                    assert n==(1 if not h else -1)*(counts[names[a]][outcome]-counts[names[b]][outcome])
                    row['net']=int(n)
                    if not h:
                        row.update(wins=int((v==1).sum()),losses=int((v==-1).sum()))
                        assert row['wins']-row['losses']==n
                if k in PRIMARY and h==0:
                    row['joint']=[pp-width,pp+width]
                record[outcome]=row
            result[k]=record
    return dict(counts=counts,primary=list(PRIMARY),joint_half_width=width,bootstrap=reps,contrasts=result)


def run(root):
    proofs={m:binding(root,m) for m in ORDER}
    groups={}
    for j,origin in enumerate(ORIGINS):
        _,v=lookup(root,origin,64000)
        group=[proofs[m][1] for m in ORDER[j*3:j*3+3]]
        check_group(group)
        a=group[0]
        assert v['model']['sha']==a['start']
        assert v['changes'][-1]['network']==a['classifier'] and v['changes'][-1]['sha']==a['risk']
        groups[origin]=v['log']
    assert len({s['sha'] for _,s in proofs.values()})==6
    report,panel,slots=matched(root,proofs,65000)
    verify(report)
    stats=effects(panel,slots)
    for m in ORDER:
        assert stats['counts'][m]['clean']==report['totals'][m]['success']
    return dict(**report,**stats,parents=groups)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==2
        print(json.dumps(run(root),indent=2,allow_nan=False))
