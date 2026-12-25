"""Independent, inclusive histories including warm starts and simultaneous completions."""
import numpy as np
import torch
from loan_order import LoanOrder,FULL,REF,ROOM,CHECK,FIRST,CLOCK,LAST,REFERENCE,SPACE,budgets,new_count


def principal(seed):
    rng=np.random.default_rng(seed)
    order=torch.from_numpy(rng.permutation(FULL))
    index=23100+seed
    rank=seed//2%2
    rule=LoanOrder(order,index,rank,8,source='new8')
    pool=np.sort(order.numpy()[REF+ROOM:])
    records=[set() for _ in range(4)]
    b=np.zeros(FULL,dtype=int)
    offset=0
    warm=None
    for t in CHECK:
        size=(128,0,34+t%41,1,t%19,54 if t%8==0 else 0,33,68,65)[seed]
        born=rng.choice(pool,size=size,replace=False)
        b[born]=t
        b[(t-b)>349]=t-1
        a=t-b
        net=rng.integers(-1,4,FULL) if t%18 else -np.ones(FULL)
        z=torch.from_numpy(np.c_[-net,net].astype(float))
        got=rule.choose(t,torch.from_numpy(a),z)
        expected=np.zeros((FULL,4),dtype=bool)
        fresh=int((a[pool]==0).sum())
        assert got.k==min(64,fresh) and got.fresh==fresh
        eligible=pool[(a[pool]>=8)&(a[pool]<=128)&(net[pool]>0)]
        ranked=eligible[np.lexsort((eligible,-net[eligible]))]
        offers=[32,32,16,64] if t%8==0 else [0,0,16,0]
        limits=[min(fresh//2 if j in (0,2) else fresh,n) for j,n in enumerate(offers)]
        for j,count in enumerate(limits):
            for lane in ranked:
                if not count:
                    break
                key=int(lane),int(b[lane])
                if key not in records[j]:
                    expected[lane,j]=True
                    records[j].add(key)
                    count-=1
        assert records[0]<=records[1]<=records[3]
        assert rule.diag['plan']==offers and rule.diag['limits']==limits
        assert got.taken==expected.sum(0).tolist()
        if t==FIRST-4:
            warm=[s.copy() for s in records]
        src=np.flatnonzero(expected.any(1))
        np.testing.assert_array_equal(got.source,src)
        np.testing.assert_array_equal(got.membership,expected[src])
        n=len(src) if t>=FIRST else 0
        assert torch.equal(got.destination,order[REFERENCE+offset:REFERENCE+offset+n])
        offset+=n
    assert rule.finish()==offset<=SPACE
    if seed==1:
        assert not offset
    if seed==3:
        assert offset and not records[0] and not records[2]
    for i,j in ((0,1),(1,3),(0,3)):
        u=records[i]-warm[i]
        v=records[j]-warm[j]
        assert (u-v)<=warm[j]
        assert len(records[j]-records[i])-len(warm[j]-warm[i])==len(v-u)-len(u-v)


def tests():
    assert len(CHECK)==95 and CHECK[0]==4 and len(CLOCK)==8 and LAST==384
    assert REFERENCE==128 and SPACE==640 and FULL-REFERENCE-SPACE==3328
    max_total=0
    for t in CLOCK:
        for n in range(3329):
            plan,k=budgets(t,n)
            expect=[min(32,n//2),min(32,n),min(16,n//2),min(64,n)] if t%8==0 else [0,0,min(16,n//2),0]
            assert k==expect
        max_total+=sum(k)
    assert max_total==SPACE
    order=torch.arange(FULL-1,-1,-1)
    a,b,c,d=order[[0,REF,-1,-2]].tolist()
    entries=[(351,c),(352,a),(352,b),(352,c),(383,d),(384,d),(415,c)]
    raw=torch.tensor([(i*FULL+j,0) for i,j in entries])
    assert new_count(dict(resets=raw,order=order))==2
    for seed in range(9):
        principal(seed)
    print('LOAN_ORDER_OK',9*len(CHECK),'joint decisions, all budgets, warm history, birth boundaries')


if __name__=='__main__':
    torch.set_num_threads(2)
    tests()
