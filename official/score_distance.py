"""Match terminal actions to the last split on the same physical lineage."""
import numpy as np
from score_split import LIMIT

BINS=('unbranched','one','two_to_five','six_to_32','over_32')


def timing(times,rows,n,ticks):
    """An event just before the terminal action has a lead of one."""
    start,end,root,slot,path=times
    lane=(start==0).cumsum(dtype=np.int64)-1
    assert lane.min()==0 and lane.max()==n-1 and len(lane)==len(path)
    terminal=lane*ticks+end-1
    assert (np.diff(terminal)>0).all()
    transition,parent,place,safety=rows[:,:4].astype(np.int64).T
    done=transition//n
    key=transition%n*ticks+done
    index=np.searchsorted(terminal,key)
    assert (index<len(terminal)).all() and np.array_equal(terminal[index],key)
    assert np.array_equal(root[index],parent) and np.array_equal(slot[index],place)
    fork=start[index]
    product=path[index]
    branched=product>1
    assert ((product>=1)&(product<=LIMIT)).all()
    assert (fork>=parent//n).all() and np.array_equal(branched,fork>parent//n)
    lead=done+1-fork
    assert ((lead>=1)&(lead<=350)).all() and (done-parent//n<350).all()
    bucket=np.where(branched,1+np.searchsorted([1,5,32],lead),0)
    # GAE can propagate the child terminal through this fork only if the
    # prefix and terminal are in the same 32-action rollout.
    within=branched&(fork%32!=0)&(fork//32==done//32)
    blocked=product*2>LIMIT
    loss=rows[:,5].astype(np.float32).astype(float)
    assert (loss>0).all() and np.isin(safety,[0,1]).all()
    def cells(mask):
        return dict(count=int(mask.sum()),roots=len(np.unique(parent[mask])),
                    mass=float(loss[mask].sum()),at_limit=int((mask&(product==LIMIT)).sum()),
                    cannot_double=int((mask&blocked).sum()),same_rollout=int((mask&within).sum()))
    def table(mask):
        parts={k:cells(mask&(bucket==i)) for i,k in enumerate(BINS)}
        total=cells(mask)
        for k in ('count','at_limit','cannot_double','same_rollout'):
            assert total[k]==sum(v[k] for v in parts.values())
        assert abs(total['mass']-sum(v['mass'] for v in parts.values()))<1.e-7
        return dict(total=total,by_lead=parts,within5=cells(mask&branched&(lead<=5)),
                    within32=cells(mask&branched&(lead<=32)),any_split=cells(mask&branched))
    return dict(safety=table(safety==1),timeout=table(safety==0))
