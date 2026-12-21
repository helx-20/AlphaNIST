"""Frozen five-task policy pilot. Only pre-action observations are inputs."""
import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path

import torch
from torch import nn
from capture import check_disjoint
from cloud_codec import restore


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return torch.load(p, map_location='cpu', weights_only=True)


def features(policy, tables, mesh, poses):
    # Fixed stride in each 256-point group. Equivalent to subsampling the actor cloud.
    f,h,r,b = tables
    subset = (f[:,::16],h[:,::16],r[::16],b[::16])
    cloud = restore(subset,(mesh,poses))
    assert cloud.size(1)==144 and policy.size(1)==150
    return torch.cat((policy,cloud),1)


def read(folder, model_hash):
    data = json.loads((folder/'index.json').read_text())
    assert data['bank']==digest(folder/'bank.pt') and data['horizon_steps']==375
    xs,ys,ts,ms=[],[],[],[]
    seeds=set()
    for row in data['trials']:
        seed=row['seed']
        from five import TASKS
        assert [row['names'][i] for i in (6,14,13,8,19)]==list(TASKS)
        assert seed not in seeds and row['sha']==model_hash and row['factor']==.9
        seeds.add(seed)
        d=load(folder/f'batch-{seed}.pt')
        assert d['row']==row and d['bank']==data['bank'] and d['max_error']<=1e-5
        lengths=torch.tensor(row['length'])
        assert len(lengths)+row['excluded']==2560 and torch.equal(lengths,d['offsets'].diff())
        flags=torch.tensor(row['outcome']).bool()
        failed=flags[:,:3].any(1) | ~flags[:,3]
        y=failed.repeat_interleave(lengths)
        assert torch.equal(y,d['step_failed']) and torch.equal(failed,d['failed'])
        ys.append(y)
        ts.append(torch.arange(len(y))-d['offsets'][:-1].repeat_interleave(lengths))
        ms.append(d['mesh'])
        for p,m,t in zip(*(d[k].split(8192) for k in ('policy','mesh','poses')),strict=True):
            xs.append(features(p,d['tables'],m,t))
    x,y,t,m=map(torch.cat,(xs,ys,ts,ms))
    assert torch.isfinite(x).all() and len(x)==len(y)==len(t)==len(m)
    print(folder.name,len(y),int((t==0).sum()),int(y[t==0].sum()),flush=True)
    return x,y.long(),t,m,seeds


def auc(y,p):
    pos=int(y.sum())
    if not 0<pos<len(y):
        return None
    vals,order=p.sort()
    ranks=(torch.searchsorted(vals,vals)+torch.searchsorted(vals,vals,right=True)+1).double()/2
    return (float(ranks[y[order].bool()].sum())-pos*(pos+1)/2)/(pos*(len(y)-pos))


class Risk(nn.Module):
    def __init__(self,outputs=2):
        super().__init__()
        if outputs not in (2,3):
            raise ValueError('Expected a binary or three-cause classifier')
        self.register_buffer('mu',torch.zeros(294))
        self.register_buffer('sd',torch.ones(294))
        self.layers=nn.Sequential(nn.Linear(294,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,outputs))

    def forward(self,x):
        return self.layers(((x-self.mu)/self.sd).clamp(-10,10))


@torch.no_grad()
def predict(net,x):
    return torch.cat([net(b) for b in x.split(8192)])


def fit(train,valid,early=None,*,outputs=2,sampling=None,one_epoch=False):
    torch.manual_seed(731)
    net=Risk(outputs)
    x,y=train[:2]
    if sampling is None:
        sd,mu=torch.std_mean(x,dim=0)
    else:
        from episode_draw import moments
        picked=sampling.draw(1)
        sd,mu=moments(x,picked)
    net.mu.copy_(mu)
    net.sd.copy_(sd.clamp_min(1e-5))
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    ce=nn.CrossEntropyLoss()
    history=[]
    best=reference=float('inf')
    for epoch in itertools.count(1):
        if sampling is None:
            batches=torch.randperm(len(y)).split(2048)
        else:
            if epoch>1:
                picked=sampling.draw(epoch)
            batches=picked[torch.randperm(len(picked))].split(2048)
        for step,i in enumerate(batches,1):
            loss=ce(net(x[i]),y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if early is not None and epoch==1 and step%50==0 and step<len(batches):
                v=float(ce(predict(net,valid[0]),valid[1]))
                assert 0<=v<float('inf')
                early[step]=v
                if v<best:
                    best,at,state=v,epoch,copy.deepcopy(net.state_dict())
        v=float(ce(predict(net,valid[0]),valid[1]))
        assert 0<=v<float('inf')
        if early is not None and epoch==1:
            early[step]=v
        history.append(v)
        print('VALID',epoch,v,flush=True)
        if one_epoch:
            assert epoch==1
            return net.eval(),epoch,history
        if v<best:
            best,at,state=v,epoch,copy.deepcopy(net.state_dict())
        if v<reference*.999:
            reference,last=v,epoch
        if epoch-last>=6:
            net.load_state_dict(state)
            return net.eval(),at,history


def measures(a,b):
    return dict(n=len(a),fail=int(a.sum()),auc=auc(a,b),
                brier=float((a-b).square().mean()) if len(a) else None)


def task_metrics(y,p,t,m):
    from five import TASKS
    out={}
    for name,mask in [('start',t==0),('step20',t==20),('step40',t==40),('all',t>=0)]:
        rows={}
        for task,idx in zip(TASKS,(6,14,13,8,19),strict=True):
            k=mask & (m==idx)
            rows[task]=measures(y[k],p[k])
        assert sum(r['n'] for r in rows.values())==int(mask.sum())
        out[name]=rows
    return out


def report(net,split):
    x,y,t,m,_=split
    p=predict(net,x).softmax(1)[:,1]
    out={}
    for name,mask in [('all',t>=0),('start',t==0),('step20',t==20),('step40',t==40),('RJ45',m==19),('RJ45_start',(m==19)&(t==0))]:
        a,b=y[mask],p[mask]
        out[name]=measures(a,b)
    out['within_task']=task_metrics(y,p,t,m)
    return out


def main(prefix,model,refine=False):
    torch.set_num_threads(4)
    root=prefix.parent.parent
    folders=[prefix.with_name(prefix.name+'-'+k) for k in ('train','valid','diag')]
    banks=[load(root/'eval7341/five7341.pt'),load(root/'validation8741/bank.pt')]
    for f in folders:
        bank=load(f/'bank.pt')
        for other in banks:
            check_disjoint(bank,other)
        banks.append(bank)
    sha=digest(model)
    train,valid,diag=[read(f,sha) for f in folders]
    for a,b in itertools.combinations((train,valid,diag),2):
        assert a[-1].isdisjoint(b[-1])
    early={} if refine else None
    net,epoch,curve=fit(train,valid,early)
    summary=dict(sha=sha,banks=[digest(f/'bank.pt') for f in folders],epoch=epoch,
                 seed=731,valid_ce=curve,diagnostic=report(net,diag))
    if refine:
        update=min(early,key=early.get) if epoch==1 else epoch*max(early)
        summary.update(first_epoch_ce=early,best_update=update)
    with prefix.with_suffix('.pt').open('xb') as file:
        torch.save(dict(model=net.state_dict(),summary=summary),file)
    with prefix.with_suffix('.json').open('x') as file:
        json.dump(summary,file,allow_nan=False,indent=2)
    print(summary,flush=True)


if __name__=='__main__':
    if len(sys.argv)!=3 and not (len(sys.argv)==4 and sys.argv[3]=='--refine'):
        sys.exit('state_risk.py PREFIX MODEL [--refine]')
    main(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)==4)
