"""Audit table closure, device totals, and chronology of the very short replay buckets."""
from copy import deepcopy
import numpy as np
import midway_note as m


def rank(arm,seed):
    steps=np.zeros((7,5,2),np.int64)
    drawn=np.zeros_like(steps)
    closed=np.zeros((7,5,5),np.int64)
    missing=np.zeros((6,5),np.int64)
    for i in range(1,7):
        for task in range(5):
            n=i*100+task
            closed[i,task]=[n,i,task,1,0]
            missing[i-1,task]=i+task
            drawn[i,task,1]=closed[i,task].sum()+missing[i-1,task]
            steps[i,task,int(i>=5)]=drawn[i,task,1]*2
    steps[0,0,0]=524288000-steps.sum()
    half=dict(bands=m.BANDS,endings=m.ENDINGS,lead=8 if arm=='E' else 24,late_eighths=4 if arm=='E' else 7,
              steps=steps.tolist(),drawn=drawn.tolist(),closed=closed.tolist(),open=missing.tolist())
    per=np.zeros((3,5,5),np.int64)
    for t in range(5):
        v=closed[1:,t].sum(0)
        per[2,t]=[steps[1:,t].sum(),v.sum(),v[0],v[1]+v[2]+v[3],v[4]]
    return dict(steps=524288000,seed=seed,recovery=dict(half=half,played=int(drawn.sum()),per_group=per.tolist()))


def test():
    for arm in ('E','Z'):
        r=dict(total=dict(steps=1048576000),age=88000,updates=4000,ranks=[rank(arm,k) for k in (80,81)])
        t=m.table(r,arm)
        assert t.shape==(6,5,8) and t[1,4,2]==408 and t[1,4,4]==8
        np.testing.assert_array_equal(t[:,:,0],t[:,:,2:].sum(2))
        for p in ('open','steps','drawn','closed','lead','late_eighths'):
            x=deepcopy(r)
            q=x['ranks'][1]['recovery']['half']
            if p in ('open','steps','drawn','closed'):
                y=np.array(q[p])
                y.flat[-1]+=1
                q[p]=y.tolist()
            else:
                q[p]+=1
            try:
                m.table(x,arm)
            except AssertionError:
                continue
            raise AssertionError(p)
    print('short-episode accounting OK')


if __name__=='__main__':
    test()
