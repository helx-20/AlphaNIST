"""Train one three-way classifier from the two ranks. Never use held paths in optimization."""
import torch
import torch.nn.functional as F
from refresh_fit import signature,LR,BATCH,SEED
from rolling_samples import N,validate,weights
from state_risk import Risk,digest,load


def quality_frame(net,x,y,w,t):
    logits=torch.cat([net(b) for b in x.split(8192)]).double()
    ce=F.cross_entropy(logits,y,reduction='none')
    s=logits.softmax(1)[:,1:].sum(1)
    bad=(y!=0).double()
    table=[]
    for task in range(5):
        ids=torch.where(t==task)[0]
        if not len(ids):
            continue
        i=ids[s[ids].argsort(descending=True,stable=True)]
        cap=w[i].sum()*.01
        take=torch.minimum((cap-w[i].cumsum(0)+w[i]).clamp_min(0),w[i])
        assert abs(float(take.sum()-cap))<1e-6
        table.append(dict(task=task,mass=float(cap),bad=float(w[i]@bad[i]),hit=float(take@bad[i])))
    hit=sum(d['hit'] for d in table)
    mass=sum(d['mass'] for d in table)
    total=float(w@bad)
    return dict(log_loss=float(w@ce/w.sum()),failure_brier=float(w@(s-bad).square()/w.sum()),
                top_rate=hit/mass,coverage=hit/total if total else None,tasks=table)


@torch.no_grad()
def quality(net,x,y,w,t):
    return {key:quality_frame(net,x[:,i],y,w.double(),t)
            for i,key in enumerate(('initial','uniform'))}


def stats(m):
    y=m[:,5].long()
    return dict(paths=len(y),classes=torch.bincount(y,minlength=3).tolist(),
                mass=torch.zeros(3,dtype=torch.float64).index_add_(0,y,weights(m).double()).tolist())


@torch.inference_mode(False)
@torch.enable_grad()
def train(old,files,cohort,n=N):
    with torch.random.fork_rng(devices=[]):
        net=Risk(3)
    assert all(v.device.type=='cpu' for v in old.values())
    net.load_state_dict(old)
    first=signature(old)
    assert signature(net.state_dict())==first
    parts=[]
    sources=[]
    for rank,path in enumerate(files):
        d=load(path)
        assert d['rank']==rank and d['network']==first
        check=validate(d,cohort,n)
        sources.append(dict(sha=digest(path),rank=rank,train=stats(d['meta'][~check]),
                            held=stats(d['meta'][check])))
        parts.append((d['x'],d['meta'],check))
    assert len(parts)==2
    x,m,check=[torch.cat(v) for v in zip(*parts)]
    del parts,d
    assert 0<check.sum()<len(check)
    y=m[:,5].long()
    w=weights(m)
    i=torch.where(~check)[0]
    val=(x[check],y[check],w[check],m[check,7])
    before=quality(net.eval(),*val)
    g=torch.Generator(device='cpu').manual_seed(SEED+cohort.at)
    order=i[torch.randperm(len(i),generator=g)]
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    net.train()
    for batch in order.split(BATCH):
        # One episode contributes p/q times the mean loss of its two pre-action frames.
        logits=net(x[batch].flatten(0,1))
        ce=F.cross_entropy(logits,y[batch].repeat_interleave(2),reduction='none')
        loss=(ce.view(-1,2).mean(1)*w[batch]).sum()/BATCH
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    state=net.state_dict()
    for name in ('mu','sd'):
        assert torch.equal(state[name],old[name])
    last=signature(state)
    assert last!=first and all(torch.isfinite(z).all() for z in state.values())
    result=dict(at=cohort.at,first_birth=cohort.start,hold=cohort.check,stop=cohort.stop,
                lr=LR,batch=BATCH,steps=(len(i)+BATCH-1)//BATCH,seed=SEED+cohort.at,
                threads=torch.get_num_threads(),sources=sources,previous=first,current=last,
                before=before,after=quality(net,*val))
    return dict(model=state,summary=result)
