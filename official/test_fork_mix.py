"""Small literal action-by-action counter and counterexamples for the reset bookkeeping."""
import numpy as np
from fork_mix import COUNT,windows,decompose


def exercise(seed):
    rng=np.random.default_rng(seed)
    w=12
    cut=20
    span=13
    tasks=np.arange(5)
    at,slot,moves,failed=[],[],[],[]
    done=np.ones(w,bool)
    copy=np.zeros(w,bool)
    split=np.zeros(w,bool)
    env=np.full(w,-1,int)
    root=env.copy()
    result=np.zeros((2,len(COUNT),5),np.int64)
    late=0
    for tick in range(cut+span+1):
        box=0 if tick<cut else 1
        record=cut-span<=tick<cut+span
        row=result[box]
        def add(k,t):
            if record:
                row[COUNT.index(k),t]+=1
        if tick in (cut-span,cut,cut+span):
            for k in np.flatnonzero(~done):
                if tick>=cut:
                    result[int(tick>cut),COUNT.index('carry_out'),env[k]]+=1
                add('carry_in',env[k])
        old=np.flatnonzero(~(done|copy|split))
        for k in np.flatnonzero(done):
            offer=int(rng.integers(5))
            if len(old) and (tick==cut or rng.random()<.3):
                src=int(old[-1])
                old=old[:-1]
                if seed%2==0:
                    offer=env[src]
                moves.append([tick,src,k,0,root[src],env[src],offer,tick-root[src]//w,0,0,0])
                copy[k]=split[src]=split[k]=True
                env[k]=env[src]
                root[k]=root[src]
                add('dropped',offer)
                add('copies',env[k])
                late+=tick==cut
            else:
                copy[k]=split[k]=False
                env[k]=offer
                root[k]=tick*w+k
                add('opened',offer)
                if tick==cut:
                    add('opened_prior',offer)
            at.append(tick*w+k)
            slot.append(offer)
            add('offers',offer)
        if tick==cut+span:
            break
        done=rng.random(w)<.32
        for i in range(w):
            add('steps',env[i])
            if done[i]:
                add('completed',env[i])
                if copy[i]:
                    add('copy_completed',env[i])
                kind=int(rng.integers(3))
                if kind:
                    failed.append((tick*w+i,root[i],env[i],int(kind==1),0,0,0))
                add(('clean','safety','timeout')[kind],env[i])
    args=[np.asarray(v) for v in (at,slot,tasks,moves,failed)]
    def run():
        return windows(*args,cut,span,w)
    np.testing.assert_array_equal(run(),result)
    args[3][0,6]=125
    try:
        run()
    except AssertionError:
        pass
    else:
        raise AssertionError('bad omitted slot')
    return result,late


def test():
    cases=[exercise(i) for i in range(100)]
    assert sum(t for r,t in cases)>50
    raw=sum(r for r,t in cases)
    for k in ('opened_prior','copies','copy_completed','carry_in'):
        assert raw[:,COUNT.index(k)].sum()>0
    x=decompose(raw)
    a,b=np.asarray(x['raw'])
    np.testing.assert_allclose(b-a,np.sum(np.asarray(x['mix'])+np.asarray(x['within']),axis=1))
    y=decompose(raw[::-1])
    for k in ('mix','within'):
        np.testing.assert_allclose(x[k],-np.asarray(y[k]))
    print('PASS 100 literal reset ledgers, simultaneous resets, boundary borrows, identical slots and reversals')


if __name__=='__main__':
    test()
