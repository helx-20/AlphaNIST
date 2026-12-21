"""Synthetic coverage for repeat splits, scheduling, weights, resets and censored suffixes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from tree_split import plan,transfer,TreeAudit,WEIGHTS,equal_pairs
from tree_slots import SlotAudit


def test_joint_pairs():
    lo=torch.tensor(.5)
    hi=torch.nextafter(lo,lo+1)
    origin=torch.tensor([lo,hi,lo,hi,lo,hi,1.125,1.125,1.125])
    score=torch.arange(9)/10
    ids=equal_pairs(torch.arange(9),origin,score)
    assert ids.tolist()==[0,2,1,3,6,7]
    for k in [0,1]:
        assert len(equal_pairs(torch.arange(k),origin,score))==0
    # Exactly three pairs and three singletons available to each task.
    task=torch.arange(5).repeat_interleave(100)
    rank=torch.arange(500)%100
    ratio=origin[rank%9].clone()
    b=torch.where((rank<9)|(rank>=90),1.,.5)
    p=plan(task,torch.ones_like(task),b,rank/100,torch.Generator().manual_seed(99),origin=ratio)
    assert p.fan.tolist()==[4]*5 and len(p.dst)==15
    assert (ratio[p.dst]==ratio[p.keep]).all()
    assert torch.equal(torch.cat((p.dst,p.keep)).sort().values%100,ids.sort().values.repeat(5))
    before=b*ratio
    ratio[p.dst]=ratio[p.src[p.owner]]
    transfer(b,torch.zeros_like(task),p)
    for t in range(5):
        mask=task==t
        assert (b*ratio)[mask].double().sum()==before[mask].double().sum()


def test_plan():
    task=torch.arange(500)%5
    age=torch.ones_like(task)
    scores=torch.arange(500)/500
    weight=torch.ones_like(scores)
    last=torch.arange(500)
    before=last.clone()
    gen=torch.Generator().manual_seed(37)
    rng=torch.get_rng_state()
    p=plan(task,age,weight,scores,gen)
    assert torch.equal(torch.get_rng_state(),rng)
    assert p.fan.tolist()==([8,4,4]+[2]*7)*5
    assert len(p.src)==50 and len(p.dst)==100 and torch.equal(p.tier,p.fan)
    assert len(torch.cat((p.src,p.dst,p.keep)).unique())==250
    for j in range(5):
        assert (task[p.src]==j).sum()==10
        assert (task[p.dst]==j).sum()==(task[p.keep]==j).sum()==20
    transfer(weight,last,p)
    assert torch.equal(last[p.dst],before[p.src[p.owner]])
    assert (weight[p.keep]==2).all()
    for i,idx in enumerate(p.src):
        assert weight[idx]+weight[p.dst[p.owner==i]].sum()==1.
    for j in range(5):
        assert weight[task==j].sum()==100.
    # The most critical parent has 1/8 mass and so can now only split in two.
    r=plan(task,age,weight,scores,gen)
    same=r.src==p.src[0]
    assert same.sum()==1 and r.tier[same]==4 and r.fan[same]==2  # 80 eligible per task
    transfer(weight,last,r)
    assert weight[p.src[0]]==1/16
    assert not (plan(task,age,weight,scores,gen).src==p.src[0]).any()
    assert not len(plan(task,age*0,weight,scores,gen).src)
    assert not len(plan(task,age,weight*.0+.5,scores,gen).src)
    # Very few untreated lanes. The requested fan can be reduced, never oversubscribed.
    u=torch.full((100,),.5)
    for k,expected in [(1,0),(2,2),(6,4),(14,8)]:
        u[:k]=1
        z=plan(task[:100]*0,age[:100],u,scores[:100],gen)
        assert len(z.src)==int(expected>0)
        if expected:
            assert int(z.fan[0])==expected
    for n_units,want in [(10,[4,2,2]),(12,[4,4]),(13,[4,4]),(16,[8,2])]:
        u.fill_(.5)
        u[:n_units]=1.
        z=plan(task[:100]*0,age[:100],u,scores[:100],gen)
        assert z.fan.tolist()==want and len(z.dst)==n_units//2
    # A high request of seven with six available pairs can leave three
    # further binary splits when the next candidates all have weight 1/8.
    u.fill_(.125)
    u[:12]=1.
    u[-1]=1.
    z=plan(task[:100]*0,age[:100],u,scores[:100],gen)
    assert z.fan.tolist()==[4,2,2,2]
    # Both members of every adjacent low pair can survive.
    keep=torch.stack([plan(task,age,torch.ones(500),scores,gen).keep for _ in range(80)])
    assert (keep.min(0).values!=keep.max(0).values).all()


def simulate(prefix,rank,n=500,ticks=1280,block=None,*,period=32,ratios=None):
    task=torch.arange(n)%5
    age=torch.zeros(n,dtype=torch.long)
    scores=torch.arange(n)/n
    weight=torch.ones_like(scores)
    last=torch.zeros_like(task)
    audit=TreeAudit(n,'cpu',prefix)
    gen=torch.Generator().manual_seed(rank+5)
    audit.slots=SlotAudit(task,['test'])
    slots=torch.arange(n)
    copies=0
    blocks=[]
    for tick in range(ticks):
        if tick and tick%period==0:
            origin=ratios[slots] if ratios is not None else None
            p=plan(task,age,weight,scores,gen,origin=origin)
            if len(p.src):
                before=weight.clone()
                ids=audit.open(tick,task,age,scores,weight,p)
                age[p.dst]=age[p.src[p.owner]]
                scores[p.dst]=scores[p.src[p.owner]]
                slots[p.dst]=slots[p.src[p.owner]]
                transfer(weight,last,p)
                audit.check_transfer(weight,ids,slots)
                copies+=len(p.dst)
                for t in range(5):
                    assert weight[task==t].sum()==before[task==t].sum()
        age+=1
        done=(age>=350)|(torch.rand(n,generator=gen)<.02)
        fail=done & (torch.rand(n,generator=gen)<.1)
        safety=fail & ((age<350)|(slots%2==0))
        audit.add(tick+1,task,weight,done,fail,safety)
        audit.slots.add(slots,task,weight,age-1,done,fail,safety,safety)
        slots[done]=torch.where(done)[0]
        age[done]=0
        scores[done]=torch.rand(int(done.sum()),generator=gen)
        weight[done]=1
        last[done]=tick+1
        if block and (tick+1)%block==0:
            blocks.append(audit.bucket.view(6,5,3).clone().numpy())
            audit.bucket.zero_()
    audit.save(ticks,rank)
    data=torch.load(str(prefix)+f'-{rank}.pt',weights_only=True)
    assert (data['end']<0).any() and (data['end']==0).any()
    assert torch.isin(data['rows'][:,3],torch.tensor(WEIGHTS)).all()
    if block:
        return copies,blocks
    assert audit.bucket[:,0].sum()==ticks*n
    return copies,audit.bucket.view(6,5,3).numpy()


if __name__=='__main__':
    torch.set_num_threads(1)
    test_plan()
    test_joint_pairs()
    with TemporaryDirectory() as tmp:
        simulate(Path(tmp)/'segments',0)
    print('PASS')
