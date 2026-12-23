"""One same-card repeat on the two confirmation tables. Does not write threshold inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import route_evidence as evidence
import route_run as runner
from replica_choice import check,ORDER
from route_policy import Router as Standard
from route_selection import baseline,lock,panel,same
from route_tables import CONFIRM
from route_validation import assemble,paired
from state_risk import digest,load

OLD='poolplain55'
DIRECTORY=runner.directory
ORDERED=('old','step','repeat_old','repeat_step')


def validate(name):
    assert name in [m+'59' for m in ORDER]
    choice=Path('replicaChoice63.json')
    data=json.loads(choice.read_bytes())
    chosen=check(data)
    assert name==chosen+'59'
    file=Path(f'routeLock64-{name}.json')
    selected=json.loads(file.read_bytes())
    assert selected['proof']['key']==name and selected['proof']['new']==data['models'][chosen]['sha']
    assert selected['proof']['new_log']==data['models'][chosen]['log']
    step=selected['interior']['step']['level']
    assert 0<=step<1. and selected['grid']==digest(Path('routeGrid64.json'))
    return selected,dict(choice=digest(choice),lock=digest(file),repeat=digest(Path(__file__)),name=name)


def arguments(name,key,step,seed,card):
    assert seed in CONFIRM and 0<=card<2 and seed==CONFIRM[card]
    assert key in (name,OLD) and 0<=step<1.
    return key,'step',1. if key==OLD else step,seed


def directory(root,name):
    def folder(r,key,mode,level,seed):
        assert root==r and seed in CONFIRM and mode=='step' and key in (OLD,name)
        assert (key==OLD)==(level==1.)
        return root/'confirm64'/name/DIRECTORY(r,key,mode,level,seed).relative_to(root/'route64')
    return folder


def lane_hash(t):
    assert t.ndim>=2
    x=t.detach().cpu().contiguous().numpy()
    raw=x.reshape(len(x),-1).view(np.uint8)
    return torch.from_numpy(np.frombuffer(b''.join(sha256(row).digest() for row in raw),
                                           dtype=np.uint8).copy().reshape(len(x),32))


class Router(Standard):
    """Record pre-action observations and the actual sampled commands on the first two steps."""
    def forward(self,t,obs):
        if t==0:
            self.states=[]
            self.frames=[]
        assert len(self.states)==t
        if t<2:
            before=(obs['policy'].clone(),obs['perception'].clone())
        start=torch.cuda.get_rng_state(0)
        a=super().forward(t,obs)
        stop=torch.cuda.get_rng_state(0)
        self.states.append(torch.stack((start,stop)))
        if t<2:
            self.frames.append((*before,a.clone(),self.picks[t].clone()))
        return a

    def save(self,path,keep,length):
        record=super().save(path,keep,length)
        states=torch.stack(self.states)
        assert states.shape[:2]==(375,2) and len(self.frames)==2
        traces=[]
        for proprio,perception,a,new in self.frames:
            traces.append(dict(policy=lane_hash(proprio),perception=lane_hash(perception),
                               action=a.cpu(),pick=new.cpu()))
        loc=path.with_name('early-'+path.name)
        with loc.open('xb') as f:
            torch.save(dict(frames=traces,rng=states,keep=keep.cpu(),length=length.cpu()),f)
        print('REPEAT_STEP',loc.name,digest(loc),flush=True)
        return record


def compare_frames(a,b):
    left,right=a['rng'],b['rng']
    assert left.shape==right.shape and left.ndim==3 and left.shape[:2]==(375,2)
    assert left.dtype==right.dtype==torch.uint8
    equal=(left==right).all(-1)
    assert equal[0].all() and (equal[:,0]==equal[:,1]).all()
    assert (left[:,0]!=left[:,1]).any(-1).all() and (right[:,0]!=right[:,1]).any(-1).all()
    result=dict(rng_equal=int(equal[:,0].sum()),actions=len(left),frames=[])
    for t in (0,1):
        x,y=a['frames'][t],b['frames'][t]
        active=a['keep']&b['keep']&(a['length']>t)&(b['length']>t)
        assert active.dtype==torch.bool and active.ndim==1 and not x['pick'].any()
        same_choice=active&~y['pick']
        initial_old=active&~b['frames'][0]['pick']
        p=(x['policy']==y['policy']).all(1)
        c=(x['perception']==y['perception']).all(1)
        action=(x['action']==y['action']).all(1)
        unchanged_input=p&c
        stable=same_choice&unchanged_input
        before=a['frames'][0]['action']==b['frames'][0]['action']
        first_equal=(a['frames'][0]['policy']==b['frames'][0]['policy']).all(1)
        first_equal&=(a['frames'][0]['perception']==b['frames'][0]['perception']).all(1)
        same_first=initial_old&before.all(1)&first_equal
        assert same_first.shape==active.shape
        result['frames'].append(dict(keep=int(active.sum()),same_rng=bool(equal[t,0]),same_choice=int(same_choice.sum()),
            identical_input=int((active&unchanged_input).sum()),stable=int(stable.sum()),
            stable_action=int((stable&action).sum()),old_identical_first=int(same_first.sum()),
            after_same_first_diff_policy=int((same_first&~p).sum()),
            after_same_first_diff_perception=int((same_first&~c).sum()),
            after_same_first_diff_input=int((same_first&~unchanged_input).sum())))
    return result


def estimate(cells,reps=5000):
    scores,draws,groups=paired(cells,reps)
    assert len(scores)==4
    def diff(weights):
        x=np.array(weights)
        return dict(pp=float(scores@x),interval=np.percentile(draws@x,[2.5,97.5]).tolist())
    return dict(reps=reps,slots=sum(groups),order=list(ORDERED),rates=scores.tolist(),
                first=diff([-1,1,0,0]),second=diff([0,0,-1,1]),average=diff([-.5,.5,-.5,.5]),
                drift_old=diff([-1,0,1,0]),drift_step=diff([0,-1,0,1]))


def verify_early(row,idx,trace):
    n=len(row['keep'])
    x,y=row['frames']
    for frame in (x,y):
        assert frame['pick'].dtype==torch.bool and frame['pick'].shape==(n,)
        assert frame['action'].shape==(n,8)
        for k in ('policy','perception'):
            assert frame[k].shape==(n,32) and frame[k].dtype==torch.uint8
    assert np.array_equal(np.flatnonzero(row['keep'].numpy()),idx)
    length=row['length'][idx].numpy()
    assert np.array_equal(length,trace['actions'])
    initial=trace['initial_new'].astype(bool)
    assert np.array_equal(x['pick'][idx].numpy(),initial)
    active=length>=2
    second=np.where(initial,trace['first_old_return']!=2,trace['first_new']==2)
    assert np.array_equal(y['pick'][idx[active]].numpy(),second[active])


def record(root,name,stamp,params,card):
    key,mode,level,seed=params
    folder=directory(root,name)
    with patch.object(evidence,'directory',folder):
        item=evidence.read(root,*params)
    r,x=item
    assert all(r['spec'][k]==v for k,v in dict(**stamp,card=card).items())
    if key==OLD:
        assert not r['routing']['new']
    assert r['spec']['GRID64']==digest(Path('routeGrid64.json'))
    assert r['spec']['LOCK64']==stamp['lock'] and r['spec']['key']==key
    bits=[]
    for j in range(8):
        p=folder(root,*params)/f'early-gate-{seed+j}.pt'
        row=load(p)
        valid=row['keep'].numpy()
        assert valid.shape==(2560,) and valid.dtype==bool
        mask=(x['lane']//2560)==j
        idx=x['lane'][mask]%2560
        assert np.array_equal(idx,np.flatnonzero(valid))
        assert np.array_equal(row['length'][idx].numpy(),x['length'][mask])
        verify_early(row,idx,{k:v[mask] for k,v in x['trace'].items()})
        bits.append((digest(p),row))
    return item,bits


def physical(tag,j,key,level,seed,card,bits=None):
    out=Path(tag+'.out')
    f=Path(tag+f'-{j}.log')
    lines=f.read_text().splitlines()
    begin=out.read_text().splitlines()
    match,=[x for x in begin if x.startswith('ROUTE_BEGIN '+f.name+' ')]
    tokens=match.split()
    assert tokens[2:5]==[str(card),key,'step'] and float(tokens[5])==level and int(tokens[6])==seed
    assert begin[-1]=='DONE' and begin.count('EVAL_VERIFIED '+f.name+' '+str(card))==1
    assert sum(x.startswith('EVAL_DONE ') for x in lines)==8
    if bits is not None:
        assert [s for s in lines if s.startswith('REPEAT_STEP ')]==[
            f'REPEAT_STEP early-gate-{seed+i}.pt {v[0]}' for i,v in enumerate(bits)]
    return digest(f)


def repeat_difference(x,y):
    i,j=same(x,y)
    a,b=x[1],y[1]
    sy,ty=a['y'][i],b['y'][j]
    return dict(common=len(i),category=int((sy!=ty).sum()),gain=int(((sy!=0)&(ty==0)).sum()),
                loss=int(((sy==0)&(ty!=0)).sum()),length=int((a['length'][i]!=b['length'][j]).sum()))


def run(root,name):
    data,stamp=validate(name)
    assert data==lock(root,name)
    step=data['interior']['step']['level']
    rows=[]
    counts=[]
    details=[]
    for card,seed in enumerate(CONFIRM):
        suffix='ab'[card]
        old=baseline(root,seed)
        mixed=evidence.read(root,name,'step',step,seed)
        assert old[0]==data['reports'][str(seed)]['old']
        assert mixed[0]==data['reports'][str(seed)]['step']
        repeat=[]
        tapes=[]
        logs=[physical('g63gatepilot'+suffix,1,OLD,1.,seed,card),
              physical('g63gate'+name+'pick'+suffix,1,name,step,seed,card)]
        for j,key in enumerate([OLD,name]):
            args=arguments(name,key,step,seed,card)
            item,bits=record(root,name,stamp,args,card)
            repeat.append(item)
            tapes.append(bits)
            logs.append(physical('g63gaterepeat'+name+suffix,j,key,args[2],seed,card,bits))
        frames=[compare_frames(x[1],y[1]) for x,y in zip(*tapes,strict=True)]
        row=[old,mixed,*repeat]
        rows.append(assemble(row))
        counts.append([a[0] for a in row])
        details.append(dict(card=card,seed=seed,logs=logs,early=frames,
                            files=[[a[0] for a in tape] for tape in tapes],
                            old=repeat_difference(old,repeat[0]),step=repeat_difference(mixed,repeat[1])))
    panels=[panel(list(t)) for t in zip(*counts,strict=True)]
    assert panels[:2]==[data['confirm'][k] for k in ('old','step')]
    est=estimate(rows)
    np.testing.assert_allclose(est['rates'],[100*x['macro'] for x in panels],atol=1.e-10,rtol=0)
    assert validate(name)==(data,stamp)
    return dict(**stamp,level=step,panels=panels,comparison=est,records=details)


if __name__=='__main__':
    root=Path(sys.argv[1])
    name,cmd=sys.argv[2:4]
    if cmd=='report':
        assert len(sys.argv)==4
        torch.set_num_threads(2)
        print(json.dumps(run(root,name),allow_nan=False,indent=2))
    else:
        key,card=sys.argv[4:]
        card=int(card)
        data,stamp=validate(name)
        assert stamp['lock']==os.environ['LOCK64'] and stamp['choice']==os.environ['CHOICE63']
        assert data['grid']==os.environ['GRID64']
        params=arguments(name,key,data['interior']['step']['level'],CONFIRM[card],card)
        if cmd=='launch':
            with patch.object(runner,'directory',directory(root,name)):
                alternate,risk_file,spec=runner.prepare(root,*params)
            spec.update(**stamp,card=card)
            sys.argv=sys.argv[:1]
            exec(runner.build(Path(__file__).with_name('evaluate.py')),globals())
        else:
            assert cmd=='verify'
            torch.set_num_threads(2)
            result=record(root,name,stamp,params,card)[0]
            same(evidence.read(root,*params),result)
            print('CONFIRM_REPEAT',name,key,card,result[0]['success'],result[0]['record'])
