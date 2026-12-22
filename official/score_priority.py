"""Replay all intersections of score thresholds, available room and path limits."""
import numpy as np
import torch
from score_split import FAN,LIMIT,scales,rule
from task_capacity import room_by_task


def allocate(key,score,path,task,room,cut):
    """Inputs in ascending physical lane order within tick. All have positive age."""
    boundaries=np.arange(1,FAN)+.5
    priority=score.astype(np.float64)[:,None]/boundaries
    request=priority>=cut[task,None]
    eligible=request&((np.arange(2,FAN+1)*path[:,None])<=LIMIT)
    row,j=np.nonzero(eligible)
    group=key[row]
    # lexsort is stable and row-major order resolves exact ties.
    order=np.lexsort((-priority[row,j],group))
    size=np.bincount(group,minlength=len(room))
    rank=np.arange(len(group))-(size.cumsum()-size)[group[order]]
    take=order[rank<room[group[order]]]
    got=np.bincount(row[take],minlength=len(score))
    assert (got[row[take]]>j[take]).all()
    return request.sum(1),eligible.sum(1),got,size


def replay(d,times,cells,cap,events,discard,n,ticks):
    begin,end,root,slot,path=times
    lane=(begin==0).cumsum(dtype=np.int32)-1
    assert lane.min()==0 and lane.max()==n-1 and len(path)==len(lane)
    left=lane*ticks+begin
    assert (np.diff(left)>0).all()
    birth=begin*n+lane==root
    where=(discard[:,0]%n)*ticks+discard[:,0]//n
    index=np.searchsorted(left,where)
    assert np.array_equal(left[index],where) and not birth[index].any()
    birth[index]=True
    cut=np.array(scales())
    divisor,damp=rule(d.get('method','score'))
    by_task=np.zeros((2,5,FAN),dtype=np.int64)
    all_steps=d['bucket'].numpy()[:,:,0].sum(0)
    by_task[:,:,0]=all_steps-cap[:,:,0].sum(0)
    used=0
    first=0
    for a,b,v in d['scores']:
        assert a==first and b==min(a+3200,ticks)
        assert v.dtype==torch.float32 and v.shape==(b-a,n) and not v.is_cuda
        if a==0:
            assert not v[0].any()
        first=b
        arr=v.numpy()
        assert ((arr>=0)&(arr<=1)).all()
        for start in range(a,b,128):
            stop=min(start+128,b)
            piece=arr[start-a:stop-a]
            # A candidate below every first threshold cannot receive any ticket.
            i,j=np.nonzero(piece>=np.float32(cut.min()*1.5))
            t=i+start
            idx=np.searchsorted(left,j*ticks+t,side='right')-1
            assert ((lane[idx]==j)&(t<end[idx])).all()
            boundary=begin[idx]==t
            active=~(boundary&birth[idx])
            idx=idx[active]
            i,j,t=i[active],j[active],t[active]
            # A continuing lane that splits has already recorded D*k in the
            # post-copy segment. Its proposal used D from the preceding segment.
            pre=idx-boundary[active].astype(int)
            assert (root[pre]==root[idx]).all() and (slot[pre]==slot[idx]).all()
            task=cells[slot[idx]]%5
            group=i*5+task
            room=room_by_task(cap[start:stop,:,0],divisor).ravel()
            active_score=piece[i,j].astype(np.float64)
            if damp:
                active_score/=path[pre]
            raw,eligible,extra,need=allocate(group,active_score,path[pre],task,room,cut)
            assert np.array_equal(need,cap[start:stop,:,1].ravel())
            for k,val in enumerate((raw,eligible)):
                delta=np.bincount(task*FAN+val,minlength=5*FAN).reshape(5,FAN)
                by_task[k,:,1:]+=delta[:,1:]
                by_task[k,:,0]-=delta[:,1:].sum(1)
            keep=extra>0
            order=np.lexsort((j[keep],group[keep]))
            actual=events[used:used+len(order)]
            expected=np.stack((t,j,root[idx],slot[idx],raw+1,eligible+1,extra+1,extra,path[pre]),1)
            assert np.array_equal(expected[keep][order],actual),'wrong priority or destination'
            recorded=d['rows'][used:used+len(order),-1].numpy()
            assert np.array_equal(piece[i,j][keep][order],recorded)
            used+=len(order)
    assert used==len(events) and first==ticks
    assert np.array_equal(by_task,d['requests'].numpy())
