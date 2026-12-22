"""Exact mass, capacity limits, random retention, task identity and rollout statistics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from light_split import plan, transfer, LightAudit, TWELFTHS
from tree_slots import SlotAudit, summarize_slots


def choices(n,seed=0):
    t=torch.zeros(n,dtype=torch.long)
    x=torch.arange(1,n+1).flip(0).float()/n
    age=torch.ones_like(t)
    w=torch.ones_like(x)
    gen=torch.Generator().manual_seed(seed)
    return t,age,w,x,gen


def boundaries():
    for k in (50,100,200):
        for n in (k-1,k,k+1,4*k-1,4*k,4*k+1,8*k):
            p=plan(*choices(n),quota=k)
            assert len(p.src)==n//k
            assert (p.fan==4).sum()==n//(4*k)
            assert len(p.dst)==n//k+2*(n//(4*k))
    for n,fans in [(99,[]),(100,[2]),(399,[2,2,2]),(400,[4,2,2,2]),(800,[4,4]+[2]*6)]:
        p=plan(*choices(n))
        assert p.fan.tolist()==fans and p.src.tolist()==list(range(len(fans)))
        assert p.sizes==(n,0,0,0,0)
        assert len(p.dst)==sum(f-1 for f in fans)
        assert p.keep.shape==(len(p.dst),3)
    t,a,w,x,g=choices(408)
    a[:3]=0
    w[3:6]=.25
    w[6:8]=4/3
    w[8]=.5
    p=plan(t,a,w,x,g)
    assert p.sizes[0]==400 and p.src.tolist()==[8,9,10,11] and p.fan.tolist()==[2]*4
    w[8]=1
    for unassigned,expected in [(3,[]),(4,[2]),(16,[2]*4),(23,[2]*4),(24,[4,2,2,2])]:
        w[12:]=.5
        w[-unassigned:]=1
        p=plan(t,a,w,x,g)
        assert p.fan.tolist()==expected
        assert (w[p.keep]==1).all() and (w[p.dst]==1).all()
    t,a,w,x,g=choices(800)
    w[:2]=.5
    p=plan(t,a,w,x,g)
    assert p.fan.tolist()==[2]*8
    # A tie never moves a survivor or a quarter-weight child back into the pool.
    p=plan(t,a,w,torch.ones_like(x),g)
    assert p.src.tolist()==list(range(8))


def random_retention():
    t,a,w,x,g=choices(4096,44)
    state=torch.random.get_rng_state()
    h=torch.zeros(4,dtype=torch.long)
    for _ in range(300):
        p=plan(t,a,w,x,g)
        lows=torch.cat((p.dst[:,None],p.keep),1)
        assert (lows.max(1).values-lows.min(1).values==3).all()
        assert torch.equal(lows.max(1).values-p.dst,p.drop)
        h+=torch.bincount(p.drop,minlength=4)
    assert ((h/h.sum()-.25).abs()<.012).all()
    assert torch.equal(state,torch.random.get_rng_state())
    print('DROP_INDEX',h.tolist())


@torch.inference_mode()
def trace(folder,method=None):
    from light_split import schedule
    period,quota=schedule(method)
    n=4096
    gen=torch.Generator().manual_seed(989)
    slots=torch.arange(n)
    tasks=slots%5
    last=torch.zeros(n,dtype=torch.long)
    w=torch.ones(n)
    stats=LightAudit(n,'cpu',folder/'tree',method)
    stats.slots=SlotAudit(tasks,list(range(7)))
    roots=slots.clone()
    age=last.clone()
    check=0
    for tick in range(512):
        if tick and not tick%period:
            x=torch.rand(n,generator=gen)
            # Prefer a half-weight continuation on alternate inspections.
            if tick%16==0:
                x=.5*x+.5*(w==.5).float()
            p=plan(tasks,age,w,x,gen,quota=quota)
            stats.inspect(p)
            rank=tasks[p.src]
            for j in range(5):
                eligible=(tasks==j)&(age>0)&((w==1)|(w==.5))
                assert int(eligible.sum())==p.sizes[j]
                assert (rank==j).sum()<=p.sizes[j]//quota
            if not len(p.src):
                continue
            check+=len(p.dst)
            ids=stats.open(tick,tasks,age,x,w,p,slots)
            before=int((w*12).round().sum())
            s=p.src[p.owner]
            for data in (slots,roots,age):
                data[p.dst]=data[s]
            transfer(w,last,p)
            stats.check_transfer(w,ids,slots)
            assert (last[p.dst]==tick-age[p.dst]).all()
            assert int((w*12).round().sum())==before
            assert torch.unique(roots,return_counts=True)[1].max()<=4
            assert (tasks==slots%5).all()
        done=(torch.rand(n,generator=gen)<.018)|(age>=349)
        fail=done&(torch.rand(n,generator=gen)<.04)
        safety=fail&(slots%3==0)
        stats.add(tick+1,tasks,w,done,fail,safety)
        stats.slots.add(slots,tasks,w,age,done,fail,safety,safety)
        age+=1
        age[done]=0
        last[done]=tick+1
        roots[done]=(tick+1)*n+torch.where(done)[0]
        w[done]=1.
    stats.flush(512,False,False)
    stats.save(512,0)
    data=torch.load(folder/'tree-0.pt',weights_only=True)
    events=data['counts'].sum(0)
    assert check==events[4] and events[5]>0 and events[3]>0
    assert method=='narrow' or events[2]>0
    assert data['per_check'].shape==(512//period-1,5)
    if method:
        from light_report import forks
        report,_=forks(data,0,512,tasks,data['slot_totals'],method)
        assert report['copies']==check
        wrong=next(m for m in ['pulse','broad'] if m!=method)
        try:
            forks(data,0,512,tasks,data['slot_totals'],wrong)
        except AssertionError:
            pass
        else:
            raise AssertionError('wrong schedule accepted')
    assert events[4]==events[1]+2*events[2]
    by_task,_=summarize_slots(data['slot_totals'],0)
    a=data['bucket'][:,:,:3]
    assert data['twelfths']==list(TWELFTHS)
    torch.testing.assert_close(torch.stack((a[:2].sum(0),a[2],a[3])),torch.as_tensor(by_task))
    assert int(a[:,:,0].sum())==n*512
    print('LIGHT_TEST',events.tolist())


if __name__=='__main__':
    torch.set_num_threads(1)
    boundaries()
    random_retention()
    with TemporaryDirectory() as tmp:
        trace(Path(tmp))
    for m in ('pulse','sparse','narrow','broad'):
        with TemporaryDirectory() as tmp:
            trace(Path(tmp),m)
    print('LIGHT_OK')
