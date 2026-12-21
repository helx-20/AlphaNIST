"""A single age correction fitted on 966 and tested on a fresh catalog."""
from pathlib import Path
import hashlib
import json
import os
import sys

import torch

from warm_data import data
from warm_fit import locked,write_json,predict,metric,gate
from warm_model import network,ADJUST
from warm_replay import BASE,HORIZON,banks,digest,COUNTS


KNOTS=(0,64,128,192,224,256,288,320,349)
SEED=442968
RIDGE=64.
SMOOTH=128.
FIRST='f57666813b282780fc6c6f500509ad4fe4e9d0abe0ae9983bbc09514d171ad41'


def basis():
    grid=torch.arange(HORIZON,dtype=torch.double)
    knots=torch.tensor(KNOTS,dtype=torch.double)
    j=torch.searchsorted(knots,grid,right=True).clamp(1,len(knots)-1)
    t=(grid-knots[j-1])/(knots[j]-knots[j-1])
    x=grid.new_zeros(HORIZON,len(knots))
    i=torch.arange(HORIZON)
    x[i,j-1]=1-t
    x[i,j]=t
    assert (x>=0).all() and (x.sum(1)==1).all()
    return x


def solve(age,residual):
    assert age.shape==residual.shape and (age>=0).all() and (age<HORIZON).all()
    assert age.device.type=='cpu' and residual.isfinite().all()
    n=torch.bincount(age,minlength=HORIZON).double()
    y=torch.bincount(age,weights=residual.double(),minlength=HORIZON)
    x=basis()
    eye=torch.eye(len(KNOTS),dtype=torch.double)
    d=eye.diff(dim=0)
    normal=x.T@(n[:,None]*x)+RIDGE*eye+SMOOTH*(d.T@d)
    b=x.T@y
    z=torch.linalg.solve(normal,b)
    torch.testing.assert_close(normal@z,b,atol=1e-9,rtol=1e-10)
    return z


def assignment(cells):
    g=torch.Generator(device='cpu').manual_seed(SEED)
    fold=torch.full((len(cells),),-1,dtype=torch.long)
    for j in range(5):
        slots=torch.where(cells.cpu().long()%5==j)[0]
        assert len(slots)>=5
        fold[slots[torch.randperm(len(slots),generator=g)]]=torch.arange(len(slots))%5
    assert int(fold.min())==0 and int(fold.max())==4
    return fold


def correct(values,d,cells):
    assert values.shape==d.age.shape==d.target.shape and values.dtype==torch.float32
    assert torch.equal(cells[d.slot].long()%5,d.task)
    by_slot=assignment(cells)
    folds=torch.repeat_interleave(by_slot[d.slot],d.length)
    delta=values.double()-d.target.double()  # observed failure minus predicted failure
    x=basis()
    oof=torch.empty_like(values)
    parts=[]
    for j in range(5):
        keep=folds==j
        train=~keep
        h=solve(d.age[train],delta[train])
        oof[keep]=values[keep]-(x@h).float()[d.age[keep]]
        parts.append(dict(fold=j,slots=int((by_slot==j).sum()),episodes=int((by_slot[d.slot]==j).sum()),
                          transitions=int(keep.sum()),heights=h.tolist()))
    full=solve(d.age,delta)
    fit=values-(x@full).float()[d.age]
    return dict(seed=SEED,folds=parts,knots=list(KNOTS),ridge=RIDGE,smooth=SMOOTH,
                assignment=hashlib.sha256(by_slot.numpy().tobytes()).hexdigest(),
                heights=full.tolist()),oof,fit


def original(private):
    first=private/'check.json'
    assert digest(first)==FIRST
    old=json.loads(first.read_text())
    d,key,state=locked(private,old['development'])
    assert old['source']==BASE and old['selected']==key=='clock'
    assert old['artifact']==d['candidates'][key]['artifact']
    assert old['sample']['stream']['rank']==967 and old['gate']==gate(old['report'])
    assert not old['gate']['passed']
    return d,old,state


def fit(root):
    private=root/'target20/valueReplay/fit'
    dest=private/'calibration.json'
    assert not dest.exists() and not (private.parent/'live-968').exists()
    d,old,state=original(private)
    dev=data(root,(966,))
    assert dev.inputs==d['development']
    values=predict(network(state,True,zero=False),dev,True)
    ref=d['candidates']['clock']['report']['all_steps']['mse']
    assert abs(metric(values,dev,d['prior'])['all_steps']['mse']-ref)<1.e-7
    params,oof,full=correct(values,dev,banks(root)[966]['cells'])
    report=metric(oof,dev,d['prior'])
    fit_report=metric(full,dev,d['prior'])
    row=dict(source=BASE,development=old['development'],first_check=FIRST,base_artifact=old['artifact'],
             sample=dev.inputs[0],parameters=params,report=report,gate=gate(report),in_sample=fit_report)
    write_json(dest,row)
    print('ADJUST_LOCK',digest(dest),row['gate'],flush=True)


def calibrated(private,sha):
    path=private/'calibration.json'
    assert len(sha)==64 and digest(path)==sha
    d,old,state=original(private)
    adj=json.loads(path.read_text())
    assert adj['source']==BASE and adj['first_check']==FIRST and adj['development']==old['development']
    assert adj['base_artifact']==old['artifact'] and adj['sample']==d['development'][0]
    assert adj['gate']==gate(adj['report']) and adj['report']['prior']==d['prior']
    p=adj['parameters']
    assert p['seed']==SEED and p['knots']==list(KNOTS) and p['ridge']==RIDGE and p['smooth']==SMOOTH
    assert [v['fold'] for v in p['folds']]==list(range(5))
    assert sum(v['episodes'] for v in p['folds'])==COUNTS[966]
    curve=(basis()@torch.tensor(p['heights'],dtype=torch.double)).float()
    assert curve.shape==(HORIZON,) and curve.isfinite().all()
    return d,old,state,curve


def check(root,sha):
    private=root/'target20/valueReplay/fit'
    dest=private/'fresh.json'
    assert not dest.exists()
    d,old,state,curve=calibrated(private,sha)
    test=data(root,(968,))
    for known in d['train']+d['development']+[old['sample']]:
        assert known['stream']['signature']!=test.inputs[0]['stream']['signature']
    pred=predict(network(state,True,zero=False),test,True)
    report=metric(pred-curve[test.age],test,d['prior'])
    out=dict(source=BASE,selected='clock',artifact=sha,base_artifact=old['artifact'],first_check=FIRST,
             development=old['development'],sample=test.inputs[0],report=report,gate=gate(report))
    write_json(dest,out)
    print('FRESH_CHECK',digest(dest),out['gate'],flush=True)


def released(private,sha):
    path=private/'fresh.json'
    assert len(sha)==64 and digest(path)==sha
    result=json.loads(path.read_text())
    d,old,net,curve=calibrated(private,result['artifact'])
    assert result['first_check']==FIRST and result['base_artifact']==old['artifact']
    assert result['development']==old['development'] and result['report']['prior']==d['prior']
    assert result['source']==BASE and result['selected']=='clock' and ADJUST not in net
    assert result['gate']==gate(result['report']) and result['gate']['passed']
    stream=result['sample']['stream']
    assert stream['rank']==968 and stream['seed']==720968 and stream['k']==COUNTS[968]
    assert stream['solver']==0 and stream['actor_frozen'] and stream['source']==BASE
    assert stream['cap']==0 and stream['horizon']==HORIZON
    assert result['report']['ages']['0']['n']==COUNTS[968]
    refs=d['train']+d['development']+[old['sample'],result['sample']]
    assert len({m['stream']['signature'] for m in refs})==5
    return result,{**net,ADJUST:curve}


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    root=Path(sys.argv[1])
    if len(sys.argv)==3 and sys.argv[2]=='fit':
        fit(root)
    elif len(sys.argv)==4 and sys.argv[2]=='check':
        check(root,sys.argv[3])
    else:
        raise ValueError('Expected fit or check with a locked digest')
