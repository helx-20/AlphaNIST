"""Edge cases for simultaneous rankings, non-transferable quotas and borrowed lanes."""
import torch
from stream_order import *


def split():
    # Reserve lanes first but use the original lane number for ties.
    order=torch.arange(FULL).flip(0)
    z=torch.ones(FULL,2,dtype=torch.double)
    age=torch.zeros(FULL,dtype=torch.long)
    stream=Stream(order,12099,0,0)
    for t in CHECK:
        if t==32:
            age[:96]=32
        if t==FIRST:
            age.zero_()
            age[:32]=32
            age[32:80]=47
            z[32:80,0]=2
            z[:,1]=0.
            z[20,1]=2.
        if t==FIRST+8:
            age[:80]+=8
        if t==FIRST+16:
            age[:80]=2
        if t==FIRST+48:
            age.zero_()
            age[:POP-6]=32
        pick=stream.choose(t,age,z)
        if t==32:
            assert pick.destination.numel()==0 and pick.source.tolist()==list(range(16))
        if t==FIRST:
            assert pick.taken==[16,16,8,1]
            assert pick.source[pick.membership[:,0]].tolist()==list(range(32,48))
            assert pick.source[pick.membership[:,1]].tolist()==list(range(16))
            assert pick.source[pick.membership[:,3]].tolist()==[20]
            assert len(pick.destination)==33
        if t==FIRST+8:
            assert pick.source[pick.membership[:,0]].tolist()==list(range(48,64))
            assert pick.taken[1:]==[0,0,0]
        if t==FIRST+48:
            assert pick.k==3 and pick.fresh==6
        # Simulate new births before a subsequent check.
        age.zero_()
        if t==FIRST:
            age[:32]=32
            age[32:80]=47
    assert 0<stream.finish()<=ROOM
    assert all(sum(slots(16,t,78,rank,(1,0,0,0,0,0,0,0)))==2 for t in CLOCK for rank in (0,1))
    for k in range(LIMIT+1):
        for rank in (0,1):
            q=[slots(k,376,j,rank,(1,2,1,3,1,2,1,4)) for j in range(8)]
            assert [sum(x.count(h) for x in q) for h in range(1,5)]==[4*k,2*k,k,k]
    z.fill_(1.)
    for early in (8,16,24):
        stream=Stream(order,12000,0,early)
        for t in CHECK:
            age.zero_()
            if t==FIRST:
                age[:10]=early
                age[10:40]=34
            p=stream.choose(t,age,z)
            if t==FIRST:
                assert p.taken==[16,16,8,16]
                assert p.source[p.membership[:,3]].tolist()==[0,1,*range(10,24)]
        assert stream.finish()==18
    print('Mixed clocks, lane ties, per-rule histories, capacity, cyclic rotations and positive threshold passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    split()
