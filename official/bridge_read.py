"""Verify every trial, threshold, model and active-frame decision, then pair by bank and lane."""
import json
import numpy as np
from pathlib import Path
import sys

import torch

from bridge_rules import (DEV,CONFIRM,TEST,STAGE,ORIGINAL,OFILE,RISK,RFILE,RATES,
                          authorize,source,table,digest,location,write)


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def draw(cells,seed,nt,per_task):
    g = torch.Generator().manual_seed(seed)
    picks = []
    for task in range(nt):
        pool = torch.where(cells % nt == task)[0]
        picks.append(pool[torch.randint(len(pool),(per_task,),generator=g)])
    return torch.cat(picks)


def switches(score,pick,length,mode,level):
    assert mode in ('step','start') and np.isfinite(level) and -1<=level<=1
    assert length.ndim==1 and length.dtype.kind in 'iu' and length.min()>0 and length.max()<=375
    assert score.shape==pick.shape==(int(length.sum()),)
    assert score.dtype==np.float32 and pick.dtype==np.bool_
    assert np.isfinite(score).all() and 0<=score.min()<=score.max()<=1
    offsets=np.r_[0,length.cumsum()[:-1]]
    initial=score[offsets]
    use=score if mode=='step' else np.repeat(initial,length)
    assert np.array_equal(pick,use>level)
    changes=np.r_[False,pick[1:]!=pick[:-1]]
    changes[offsets]=False
    to_old=changes&~pick
    to_new=changes&pick
    first=lambda v:np.minimum.reduceat(np.where(v,np.arange(len(v)),len(v)),offsets)
    def first_step(mask):
        ix=first(mask)
        return np.where(ix==len(mask),0,ix-offsets+1)
    def count(mask):
        return np.add.reduceat(mask.astype(np.int32),offsets)
    before=pick[offsets]
    after=pick[offsets+length-1]
    assert np.array_equal(before.astype(int)+count(to_new)-count(to_old),after.astype(int))
    return initial,dict(actions=length,new=count(pick),switches=count(changes),
                        to_old=count(to_old),to_new=count(to_new),first_old_return=first_step(to_old),
                        first_new=first_step(pick),initial_new=before.astype(int))


def read(root,name,code,seed,card):
    folder,level,spec=authorize(root,name,code,seed,card)
    path=folder/'trials.json'
    raw=json.loads(path.read_bytes())
    spec.update(level=level,implementation=digest(Path(__file__).with_name('list.sha')))
    assert raw['routing']==spec
    p=table(root/'training',seed)
    assert spec['bank']==raw['bank']==digest(p)
    assert raw['quick_per_task']==4096 and raw['horizon_steps']==375
    b=load(p)
    assert raw['info']==b['info']
    marks=[root/OFILE,root/source(root,name)['path']]
    assert all(digest(k)==v for k,v in zip(marks,[ORIGINAL,spec['new']]))
    assert digest(root/RFILE)==RISK
    sigmas=[(load(k)['actor_state_dict']['distribution.std_param']*.4).tolist() for k in marks]
    assert len(raw['trials'])==8
    y,slots,scores,tapes,initial,gates=[],[],[],[],[],[]
    for i,r in enumerate(raw['trials']):
        assert r['sha']==ORIGINAL and r['model']=='model_113000.pt' and r['factor']==.9
        assert r['seed']==seed+i and len(bytes.fromhex(r['initial']))==32
        initial.append(r['initial'])
        assert r['excluded']==0 and r['lane']==list(range(2560))
        ids=draw(b['cells'].long(),seed+i,5,512)
        assert ids.tolist()==r['slots'] and (b['cells'][ids]//5).tolist()==r['tag']
        assert r['task']==[r['names'].index(b['info']['tasks'][j//512]) for j in range(2560)]
        length=np.asarray(r['length'])
        assert length.shape==(2560,)
        flags=np.asarray(r['outcome'])
        assert flags.shape==(2560,5) and np.isin(flags,[0,1]).all() and flags.any(1).all()
        reason=np.where(flags[:,:3].any(1),1,np.where(flags[:,3],0,2))
        assert np.all((flags[reason==2,4]==1)&(length[reason==2]==375))
        f=folder/f'gate-{seed+i}.pt'
        t=load(f)
        score=t['score'].numpy()
        pick=t['new'].numpy()
        assert r['gate']==dict(scales=sigmas,sha=digest(f),actions=int(length.sum()),new=int(pick.sum()),verified=[0,1,80,374])
        _,tape=switches(score,pick,length,'step',level)
        gates.append(r['gate']['sha'])
        y.append(reason)
        slots.append(ids.numpy())
        scores.append(score)
        tapes.append(tape)
    y=np.concatenate(y)
    sums={k:np.concatenate([t[k] for t in tapes]) for k in tapes[0]}
    new=int(sums['new'].sum())
    n=int(sums['actions'].sum())
    if code in ('old','new'):
        assert new==(0 if code=='old' else n)
    bins=np.bincount(y,minlength=3)
    out=dict(spec=spec,sha=digest(path),scales=sigmas,gates=gates,initial=initial,
             counts=bins.tolist(),actions=n,new=new,used=int((sums['new']>0).sum()),
             switches=int(sums['switches'].sum()),start=int(sums['initial_new'].sum()),
             task_success=(y==0).reshape(8,5,512).sum((0,2)).tolist())
    return out,dict(y=y,slots=np.concatenate(slots),scores=np.concatenate(scores),new=sums['new'])


def load_verified(root,name,code,seed,card):
    folder=location(root,name,code,seed,card)
    row,arrays=read(root,name,code,seed,card)
    assert json.loads((folder/'proof.json').read_bytes())==row
    return row,arrays


def certify(root,name,code,seed,card):
    row,_=read(root,name,code,seed,card)
    folder=location(root,name,code,seed,card)
    proof=write(folder/'proof.json',row)
    print('PROOF',name,code,seed,card,*row['counts'],row['new'],row['actions'],proof,flush=True)


if __name__=='__main__':
    certify(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5])
