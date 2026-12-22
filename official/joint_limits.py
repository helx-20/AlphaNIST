"""Inspect policy means on archived inputs, separately from a policy's visited states."""
import json
from pathlib import Path
import sys

import torch

from extension_fixed import (LOCK, TASKS, bindings, check_stream, digest, inference,
                             limits, load, models, network, sample, selected)


def breakdown(value,cap,mask):
    assert value.shape==(len(mask),7) and cap.shape==(7,)
    assert mask.dtype==torch.bool and mask.any() and torch.isfinite(value).all()
    assert (cap>0).all() and torch.isfinite(cap).all()
    x=value[mask].double()/cap
    flag=x.abs()>1
    first=flag[:,:6].any(1)
    last=flag[:,6]
    out=dict(n=len(x),any=int((first|last).sum()),each=flag.sum(0).tolist(),
             positive=(x>1).sum(0).tolist(),negative=(x< -1).sum(0).tolist(),
             only_seven=int((last&~first).sum()),first_six=int(first.sum()),
             excess=(x.abs()-1).clamp_min(0).mean(0).tolist())
    assert out['any']==out['only_seven']+out['first_six']
    assert all(a+b==c for a,b,c in zip(out['positive'],out['negative'],out['each'],strict=True))
    return out


def switched(before,after,cap):
    assert before.shape==after.shape and before.shape[1]==7
    def groups(v):
        mask=v.abs()>cap
        return torch.where(mask[:,:6].any(1),2,mask[:,6].long())
    a,b=groups(before),groups(after)
    table=torch.bincount(3*a+b,minlength=9).view(3,3)
    assert int(table.sum())==len(before)
    return table.tolist()


def run(root,dir_):
    train=dir_/'extensionTraining.json'
    fixed=dir_/'extensionFixed.json'
    curve=dir_/'extensionCurve.json'
    training,a,b=[json.loads(f.read_text()) for f in (train,fixed,curve)]
    assert training['lock']==a['lock']==b['lock']==LOCK
    assert a['training']==b['training']==digest(train) and b['complete']
    paths,meta=models(selected(root/'target20',LOCK),training,6)
    obs,task,desc=sample(root)
    assert desc==a['panel']
    _,_,panel,_,_=bindings(root,53000)
    data=load(root/'balanced20/drift53000/sources.pt')
    cells=load(panel)['bank']['cells'].long()
    _,slots,age,_=check_stream(data,cells)
    keep=data['tickets'][:,0]==0
    age=age[keep]
    assert torch.equal(cells[slots[keep]]%5,task)
    assert len(task)==9600 and age.min()>=1 and age.max()<350
    groups={'all':task>=0,**{name:task==j for j,name in enumerate(TASKS)},
            'age1_32':age<=32,'age33_100':(age>32)&(age<=100),'age101_349':age>100}
    cap=limits('cpu',.9).double()
    assert cap.tolist()==a['limits']
    model=network(obs)
    record={}
    means={}
    for key,(_,path) in paths.items():
        sha=digest(path)
        assert meta[key]['sha']==a['models'][key]['sha']==b['telemetry'][key]['sha']==sha
        mean,sd=inference(model,obs,load(path)['actor_state_dict'])
        assert sd.tolist()==meta[key]['std']
        x=means[key]=mean[:,:7].double()
        current={label:breakdown(x,cap,mask) for label,mask in groups.items()}
        for labels in (TASKS,('age1_32','age33_100','age101_349')):
            for field in ('n','any','only_seven','first_six'):
                assert sum(current[k][field] for k in labels)==current['all'][field]
        for j in ('all',*TASKS):
            original=a['models'][key]
            v=original['macro'] if j=='all' else original['tasks'][j]
            assert abs(current[j]['any']/current[j]['n']-v['mean_only'])<1e-12
        visited=b['action_tails'][key]['rates']['mean_only'] if key!='start' else None
        record[key]=dict(sha=sha,visited=visited,fixed=current)
    transitions={k:switched(means[k+'1'],means[k+'6'],cap) for k in ('c','m')}
    return dict(fixed=digest(fixed),curve=digest(curve),panel=desc,tasks=list(TASKS),cap=cap.tolist(),
                classes=['within','only_seven','any_first_six'],from54to59=transitions,models=record)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(4700)
    print(json.dumps(run(Path(sys.argv[1]),Path('.')),indent=2,allow_nan=False))
