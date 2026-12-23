"""Update only the three-way environment risk model from two workers' training samples."""
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from refresh_samples import N,validate
from state_risk import Risk,digest,load

LR=1e-4
BATCH=2048
SEED=454731


def signature(state):
    h=hashlib.sha256()
    for k,x in sorted(state.items()):
        x=x.detach().cpu().contiguous()
        h.update(f'{k} {x.dtype} {list(x.shape)}'.encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def top(s,y,w,task):
    """Allocate 1% of the held-out weight per task, using a fractional last item."""
    out=[]
    for t in range(5):
        ids=torch.where(task==t)[0]
        if not len(ids):
            continue
        i=ids[s[ids].argsort(descending=True,stable=True)]
        cap=w[i].sum()*.01
        take=torch.minimum((cap-w[i].cumsum(0)+w[i]).clamp_min(0),w[i])
        assert abs(float(take.sum()-cap))<1e-6
        out.append(dict(task=t,mass=float(cap),unsafe=float(w[i]@(y[i]==1).double()),
                        hit=float(take@(y[i]==1).double())))
    return out


@torch.no_grad()
def quality(net,x,y,w,t):
    logits=torch.cat([net(b) for b in x.split(8192)]).double()
    w=w.double()
    ce=F.cross_entropy(logits,y,reduction='none')
    s=logits.softmax(1)[:,1]
    table=top(s,y,w,t)
    hit=sum(d['hit'] for d in table)
    mass=sum(d['mass'] for d in table)
    bad=float(w@(y==1).double())
    return dict(log_loss=float(w@ce/w.sum()),safety_brier=float(w@(s-(y==1).double()).square()/w.sum()),
                top_rate=hit/mass,coverage=hit/bad if bad else None,tasks=table)


def stats(rows,rank):
    m=rows.long()
    y=m[:,5]
    units=m[:,6]
    roots=m[:,1]+rank*(1<<34)
    return dict(paths=len(y),roots=len(roots.unique()),classes=torch.bincount(y,minlength=3).tolist(),
                twelfths=torch.zeros(3,dtype=torch.long).index_add_(0,y,units).tolist())


@torch.inference_mode(False)
@torch.enable_grad()
def train(old,files,cohort,n=N):
    """One deterministic CPU pass. No examples or statistics from held-out starts."""
    with torch.random.fork_rng(devices=[]):
        net=Risk(3)
    net.load_state_dict(old)
    assert signature(net.state_dict())==signature(old)
    first=signature(old)
    parts=[]
    sources=[]
    for rank,path in enumerate(files):
        d=load(path)
        assert d['rank']==rank and d['network']==first
        check=validate(d,cohort,n)
        sources.append(dict(sha=digest(path),rank=rank,train=stats(d['meta'][~check],rank),
                            held=stats(d['meta'][check],rank)))
        parts.append((d['x'],d['meta'],check))
    assert len(parts)==2
    x,m,check=[torch.cat(v) for v in zip(*parts)]
    del parts,d
    assert 0<check.sum()<len(check)
    y=m[:,5].long()
    units=m[:,6].float()/12
    i=torch.where(~check)[0]
    val=(x[check],y[check],units[check],m[check,7])
    before=quality(net,*val)
    g=torch.Generator(device='cpu').manual_seed(SEED+cohort.at)
    order=i[torch.randperm(len(i),generator=g)]
    opt=torch.optim.Adam(net.parameters(),lr=LR)
    net.train()
    for batch in order.split(BATCH):
        ce=F.cross_entropy(net(x[batch]),y[batch],reduction='none')
        # Constant denominator also on the short final minibatch.
        loss=(ce*units[batch]).sum()/BATCH
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    state=net.state_dict()
    for name in ('mu','sd'):
        assert torch.equal(state[name],old[name].cpu())
    last=signature(state)
    assert last!=first and all(torch.isfinite(z).all() for z in state.values())
    result=dict(at=cohort.at,first=cohort.start,hold=cohort.check,stop=cohort.stop,
                lr=LR,batch=BATCH,steps=(len(i)+BATCH-1)//BATCH,seed=SEED+cohort.at,
                threads=torch.get_num_threads(),sources=sources,previous=first,current=last,
                before=before,after=quality(net,*val))
    return dict(model=state,summary=result)


def samples(folder,at):
    return [Path(folder)/f'paths-{at}-{j}.pt' for j in range(2)]
