"""CPU-only value regression and a sealed development choice before the check set."""
from pathlib import Path
import json
import os
import sys
import time

import torch

from warm_data import data
from warm_model import KNOTS,network,source,combine,inputs,validate
from warm_replay import BASE,digest,save,load
from warm_score import breakdown,plateau,gate,choose


BATCH=4096
SEED=448104
LR=.0001


def halves(n,epoch):
    """Same order for both architectures, with every row exactly once per pass."""
    assert epoch>=0 and n>=2
    gen=torch.Generator().manual_seed(SEED+epoch)
    perm=torch.randperm(n,generator=gen)
    return perm[:n//2],perm[n//2:]


def train_half(net,optimizer,d,order,clock):
    net.train()
    loss_sum=0.
    for take in order.split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        x=inputs(d.x.index_select(0,take),d.age[take],clock)
        residual=net(x)[:,0]-d.target[take]
        loss=residual.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        loss_sum+=float(loss.detach())*len(take)
    return loss_sum/len(order)


@torch.inference_mode()
def predict(net,d,clock):
    net.eval()
    values=torch.empty(len(d.x))
    for i in range(0,len(values),BATCH):
        s=slice(i,i+BATCH)
        values[s]=net(inputs(d.x[s],d.age[s],clock))[:,0]
    assert torch.isfinite(values).all()
    return values


def metric(values,d,prior):
    return breakdown(-values.numpy(),d.length.numpy(),d.failed.numpy(),d.slot.numpy(),d.task.numpy(),prior)


def fit(base,train,dev,clock,private,limit=20):
    """Check after every half-pass. Continuation reads only existing training state."""
    key='clock' if clock else 'plain'
    net=network(base,clock)
    optimizer=torch.optim.Adam(net.parameters(),lr=LR)
    prior=train.prior()
    records=[]
    trace=[]
    identity=dict(sha=BASE,variant=key,knots=list(KNOTS) if clock else [],batch=BATCH,
                  seed=SEED,lr=LR,inputs=[v['index'] for v in train.inputs+dev.inputs])
    step=0
    assert 0<prior<1
    for half in range(limit):
        i=half+1
        path=private/f'{key}-{i:04d}.pt'
        if path.exists():
            artifact=load(path)
            assert artifact['identity']==identity and artifact['step']==i
            net.load_state_dict(artifact['network'],strict=True)
            optimizer.load_state_dict(artifact['optimizer'])
            record=artifact['record']
            assert record['half']==i
        else:
            start=time.monotonic()
            order=halves(len(train.x),half//2)[half%2]
            loss=train_half(net,optimizer,train,order,clock)
            pred=predict(net,dev,clock)
            error=pred.double()-dev.target.double()
            mse=float(error.square().mean())
            record=dict(half=i,samples=len(order),train_mse=loss,dev_mse=mse,
                        bias=-float(error.mean()),seconds=round(time.monotonic()-start,2))
            save(path,dict(identity=identity,step=i,record=record,network=net.state_dict(),
                           optimizer=optimizer.state_dict()))
            del order,pred,error
        step=i
        records.append(record)
        trace.append(record['dev_mse'])
        print('WARM_FIT',key,record,flush=True)
        if plateau(trace):
            break
    if not plateau(trace):
        raise RuntimeError(f'{key} is still improving after {step} half-passes')
    top=trace.index(min(trace))+1
    best=load(private/f'{key}-{top:04d}.pt')
    net.load_state_dict(best['network'],strict=True)
    snapshot=combine(base,net,clock)
    pred=predict(network(snapshot,clock,zero=False),dev,clock)
    report=metric(pred,dev,prior)
    assert abs(report['all_steps']['mse']-min(trace))<1e-8
    print('WARM_DEV',key,top,gate(report),flush=True)
    return dict(identity=identity,trace=trace,records=records,best=top,report=report,
                gate=gate(report)),snapshot


def write_json(path,v):
    with path.open('x',encoding='utf-8') as f:
        print(json.dumps(v,allow_nan=False,indent=2),file=f)


def develop(root,base,limit):
    private=root/'target20/valueReplay/fit'
    private.mkdir(mode=0o700,exist_ok=True)
    dest=private/'development.json'
    assert not dest.exists()
    train=data(root,(66,67))
    dev=data(root,(966,))
    print('WARM_INPUT',len(train.x),train.prior(),len(dev.x),dev.prior(),flush=True)
    candidates={}
    for key in ('plain','clock'):
        item,weights=fit(base,train,dev,key=='clock',private,limit=limit)
        path=private/f'{key}.pt'
        if not path.exists():
            save(path,dict(source=BASE,critic=weights,variant=key,half=item['best']))
        saved=load(path)
        assert saved['source']==BASE and saved['variant']==key and saved['half']==item['best']
        assert saved['critic'].keys()==weights.keys()
        assert all(torch.equal(v,saved['critic'][name]) for name,v in weights.items())
        item['artifact']=digest(path)
        candidates[key]=item
    selected=choose(candidates)
    summary=dict(source=BASE,train=train.inputs,development=dev.inputs,prior=train.prior(),
                 candidates=candidates,selected=selected)
    write_json(dest,summary)
    print('WARM_SELECTED',selected,digest(dest),flush=True)


def locked(private,sha):
    path=private/'development.json'
    assert digest(path)==sha and len(sha)==64
    d=json.loads(path.read_text())
    key=choose(d['candidates'])
    assert d['source']==BASE and key==d['selected'] and key in ('plain','clock')
    assert [r['stream']['rank'] for r in d['train']+d['development']]==[66,67,966]
    item=d['candidates'][key]
    assert item['best']==item['trace'].index(min(item['trace']))+1
    assert abs(item['report']['all_steps']['mse']-min(item['trace']))<1e-8
    assert gate(item['report'])==item['gate'] and item['gate']['passed']
    weights=private/f'{key}.pt'
    assert digest(weights)==item['artifact']
    checkpoint=load(weights)
    assert checkpoint['source']==BASE and checkpoint['variant']==key and checkpoint['half']==item['best']
    return d,key,checkpoint['critic']


def check(root,base,sha):
    private=root/'target20/valueReplay/fit'
    dest=private/'check.json'
    assert not dest.exists()
    d,key,critic=locked(private,sha)
    clock=key=='clock'
    validate(base,critic,clock)
    target=data(root,(967,))
    new=target.inputs[0]['stream']
    assert new['signature'] not in [v['stream']['signature'] for v in d['train']+d['development']]
    pred=predict(network(critic,clock,zero=False),target,clock)
    report=metric(pred,target,d['prior'])
    result=dict(source=BASE,development=sha,selected=key,artifact=d['candidates'][key]['artifact'],
                sample=target.inputs[0],report=report,gate=gate(report))
    write_json(dest,result)
    print('WARM_CHECK',key,digest(dest),result['gate'],flush=True)


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    root=Path(sys.argv[1])
    base=source(Path('stable.path').read_text().strip())
    assert len(sys.argv)==4 and sys.argv[2] in ('fit','check')
    if sys.argv[2]=='fit':
        develop(root,base,int(sys.argv[3]))
    else:
        check(root,base,sys.argv[3])
