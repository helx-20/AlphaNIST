"""Exact edge timing, vote ownership, stale completions and independent coins."""
import torch
import numpy as np
from clock_index import Index,COIN


def test_votes(adapt):
    n=12
    x=Index(n,6,'cpu',80,adapt)
    slot=torch.arange(n)%6
    age=torch.full((n,),8,dtype=torch.long)
    age[0]=349
    age[1]=7
    flag=torch.ones(n,dtype=torch.bool)
    old=x.put(349,slot,age,flag)
    assert old.tolist()==[0,2,3,4,5] and x.clock.tolist()==[350,8,9,9,9,9]
    assert x.pointer.tolist()==[0,-1,1,2,3,4]
    empty=torch.zeros_like(flag)
    x.next=flag.repeat(50)

    def end(t,lanes,draw,failed=(),unsafe=(),last=20):
        ids=torch.tensor(lanes,dtype=torch.long)
        sl=torch.tensor(draw,dtype=torch.long)
        done=empty.clone()
        done[lanes]=True
        bad=empty.clone()
        bad[list(failed)]=True
        risk=empty.clone()
        risk[list(unsafe)]=True
        off,lead=x.pick(sl,ids)
        x.close(slot,done,bad)
        x.put(t,slot,torch.full_like(slot,last-1),risk)
        x.offset[ids]=off
        slot[ids]=sl
        return off.tolist(),lead.tolist(),x.log[-1][:,3].tolist()

    assert end(350,[9,3,4,2],[0,0,1,2])==([346,346,0,5],[4,4,0,4],[0,1,0,1])
    # Leader 3 closes successfully. The simultaneous reset cannot use the result.
    assert end(351,[3],[0])==([346],[4],[0])
    assert x.owner[0]==n
    d=2 if adapt else 4
    assert end(352,[5],[0])==([350-d],[d],[1])
    # A nonleader closes and cannot change the clock.
    end(353,[9],[2],[9],[9])
    assert x.lead[0]==d and x.owner[0]==5
    # Last legal timeout counts as failure without writing a new archive.
    end(354,[5],[1],[5])
    assert x.lead[0]==4 and x.owner[0]==n and x.clock[0]==350
    # A new full-start failure replaces the previous archive after drawing.
    assert end(355,[0],[0],[0],[0],27)==([346],[4],[1])
    assert x.clock[0]==27 and x.owner[0]==n and x.next_free==5
    assert end(356,[1],[0])==([23],[4],[1])
    end(357,[0],[0],[0],[0])
    assert x.lead[0]==4 and x.owner[0]==1 and x.moves[1,1,0]==1
    end(358,[1],[1],[1],[1])
    assert x.lead[0]==(8 if adapt else 4)
    assert end(359,[1],[0])[1]==([8] if adapt else [4])
    # A full-start failure of length eight clears only its own slot.
    old_pointer=x.pointer[4].item()
    end(360,[10],[4],[10],[10],8)
    assert x.clock[4]==8 and x.pointer[4]==old_pointer
    assert end(361,[8],[4])==([0],[0],[0])
    end(362,[8],[4],[8],[8],9)
    assert x.pointer[4]==old_pointer and x.clock[4]==9
    assert end(363,[8],[4])==([5],[4],[1])


def test_draw():
    state=torch.random.get_rng_state()
    x=Index(64,64,'cpu',81,False)
    seq=torch.arange(64)
    age=torch.full((64,),9)
    yes=torch.ones(64,dtype=torch.bool)
    x.put(10,seq,age,yes)
    g=np.random.default_rng(1116)
    for t in range(2300):
        ids=seq[:int(g.integers(0,65))]
        off,lead=x.pick(ids,ids)
        x.close(seq,seq<len(ids),~yes)
        x.offset[ids]=off
    log=torch.cat(x.log)
    assert len(log)>65536
    u=np.random.Generator(np.random.PCG64(81+COIN)).integers(0,2**32,size=len(log),dtype=np.uint32)
    assert np.array_equal(log[:,1].numpy(),(u<2**31)*6)
    assert torch.equal(state,torch.random.get_rng_state())


if __name__=='__main__':
    test_votes(True)
    test_votes(False)
    test_draw()
    print('CLOCK_VOTE_OK')
