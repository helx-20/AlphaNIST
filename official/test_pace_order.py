"""Brute-force the four histories, including odd budgets and a complete shortage at the second tick."""
import numpy as np
import torch
from pace_order import PaceOrder,FULL,REF,ROOM,CHECK,FIRST,CLOCK,LAST,split_budget,new_count


def principal(seed):
    rng=np.random.default_rng(seed)
    order=torch.from_numpy(rng.permutation(FULL))
    index=18100+seed
    rank=seed//2%2
    rule=PaceOrder(order,index,rank,8,source='new8')
    pool=np.sort(order.numpy()[REF+ROOM:])
    records=[set() for _ in range(4)]
    b=np.zeros(FULL,dtype=int)
    offset=before=reserve=0
    unused=[0,0,0,0]
    for t in CHECK:
        size=(80,0,34+t%41,1,t%19,54 if t%8==0 else 0,33,68)[seed]
        born=rng.choice(pool,size=size,replace=False)
        b[born]=t
        b[(t-b)>349]=t-1
        a=t-b
        net=rng.integers(-1,4,FULL) if t%18 else -np.ones(FULL)
        z=torch.from_numpy(np.c_[-net,net].astype(float))
        got=rule.choose(t,torch.from_numpy(a),z)
        expected=np.zeros((FULL,4),dtype=bool)
        fresh=int((a[pool]==0).sum())
        assert got.k==min(32,fresh//2)
        eligible=pool[(a[pool]>=8)&(a[pool]<=128)&(net[pool]>0)]
        ranked=eligible[np.lexsort((eligible,-net[eligible]))]
        limits=[32 if t%8==0 else 0,0,16 if t%4==0 else 0,8]
        for j in range(4):
            if j==1 and t%8==0:
                before=int(expected[:,0].sum())
                reserve=(before+1-(index+rank+t//8)%2)//2
                limits[1]=before-reserve
            if j==1 and t%8==4:
                limits[1]=reserve
            count=min(limits[j],fresh//2)
            for lane in ranked:
                if not count:
                    break
                key=int(lane),int(b[lane])
                if key not in records[j]:
                    expected[lane,j]=True
                    records[j].add(key)
                    count-=1
            unused[j]+=limits[j]-int(expected[:,j].sum())
        assert records[1]<=records[2]
        assert rule.diag['plan']==limits
        assert rule.diag['limits']==[min(v,fresh//2) for v in limits]
        if t%8==0:
            first=int(expected[:,1].sum())
        elif t%8==4:
            assert (0 if t<8 else first)+int(expected[:,1].sum())<=before
        src=np.flatnonzero(expected.any(1))
        np.testing.assert_array_equal(got.source,src)
        np.testing.assert_array_equal(got.membership,expected[src])
        n=len(src) if t>=FIRST else 0
        assert torch.equal(got.destination,order[REF+offset:REF+offset+n])
        offset+=n
    assert rule.finish()==offset<=512
    if seed==5:
        assert unused[1]>0 and rule.focus[1]<rule.focus[0]
    if seed in (1,3):
        assert offset==0


def tests():
    assert len(CHECK)==191 and CHECK[0]==2 and len(CLOCK)==16 and LAST==384
    for i in range(33):
        for rank in range(2):
            x,y=split_budget(i,18102,rank,352)
            assert x+y==i and max(x,y)<=16 and abs(x-y)<=1
            assert (y,x)==split_budget(i,18102,1-rank,352)==split_budget(i,18102,rank,360)
    order=torch.arange(FULL-1,-1,-1)
    a,b,c,d=order[[0,REF,-1,-2]].tolist()
    entries=[(351,c),(352,a),(352,b),(352,c),(383,d),(384,d),(415,c)]
    raw=torch.tensor([(i*FULL+j,0) for i,j in entries])
    assert new_count(dict(resets=raw,order=order))==2
    for seed in range(8):
        principal(seed)
    print('PACE_ORDER_OK',8*len(CHECK),'joint decisions, all odd budgets and birth boundaries')


if __name__=='__main__':
    torch.set_num_threads(2)
    tests()
