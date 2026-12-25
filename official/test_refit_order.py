"""Independent replay with dictionaries, negative merits, repeated births, ties and few resets."""
import torch
from refit_order import RefitOrder,NAMES
from stream_order import FIRST,REF,ROOM,CHECK,FULL


def run(seed):
    g=torch.Generator().manual_seed(seed)
    order=torch.randperm(FULL,generator=g)
    stream=RefitOrder(order,13123,0,8)
    assert stream.methods==NAMES
    chosen=[set() for _ in range(4)]
    ids=sorted(order[REF+ROOM:].tolist())
    start=torch.zeros(FULL,dtype=torch.long)
    cursor=0
    for i,t in enumerate(CHECK):
        newborn=torch.randperm(FULL,generator=g)
        start[newborn[:[50,0,80,15,300][i%5]]]=t
        start[t-start>=350]=t-1
        a=t-start
        x=torch.randint(-3,5,(FULL,2),generator=g).double()
        if i%7==3:
            x[:,0]=0.
        if i%9==0:
            x[:,1]=-1.
        if i==0:
            x[:]=1.
        e=stream.choose(t,a,x)
        assert len(e.source)==len(set(e.source.tolist()))
        assert not torch.isin(e.source,order[:REF+ROOM]).any()
        if i==0:
            assert e.taken==[0,16,0,16] and len(e.source)==16 and not len(e.destination)
        quota=min(16,int((a[ids]==0).sum())//2)
        assert quota==e.k
        ages=a.tolist()
        vals=x.tolist()
        for j,low in enumerate((32,8,32,8)):
            cand=[s for s in ids if low<=ages[s]<=128 and (s,t-ages[s]) not in chosen[j]]
            assert len(cand)==stream.diag['allowed'][j]
            ranked=sorted(cand,key=lambda z:-vals[z][j//2])
            use={s for s in ranked[:quota] if vals[s][j//2]>0}
            assert use==set(e.source[e.membership[:,j]].tolist())
            chosen[j].update((s,t-ages[s]) for s in use)
            assert e.taken[j]==len(use)
        assert torch.equal(e.ages,a[e.source])
        n=len(e.source) if t>=FIRST else 0
        assert torch.equal(e.destination,order[REF+cursor:REF+cursor+n])
        cursor+=n
    assert stream.finish()==cursor<=ROOM


if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in (64,114):
        run(seed)
    print('Independent mixed histories, positive-score gate, repeat starts, quota and ordering OK')
