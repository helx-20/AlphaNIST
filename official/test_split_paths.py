"""A new source child can continue an earlier copy, even when a lane id is reused."""
import numpy as np
from split_paths import one


def test():
    x=[]
    ends=[]
    safe=[]
    slots=[]
    def pair(t,slot,parent,age,b,outcomes):
        group=len(x)+1
        for role,(end,unsafe) in enumerate([*outcomes,(2*t+2,False)]):
            x.append([t,0,age,b if role!=2 else 2,parent if role!=2 else 0,
                      group,role,2,.65,int(role==1),0])
            ends.append(end)
            safe.append(unsafe)
            slots.append(slot)
    # Two starts at the same slot and time have identical failure signatures.
    # One failure is on the new copy of a copy, one on the old copy's source child.
    pair(8,0,0,8,.5,[(28,False),(-16,False)])
    pair(8,0,0,8,.5,[(28,False),(-16,False)])
    pair(8,1,0,7,.5,[(-16,False),(37,True)])
    pair(16,0,2,16,.25,[(40,False),(39,True)])
    pair(16,0,5,16,.25,[(39,True),(40,False)])
    pair(16,1,7,15,.25,[(43,True),(2*351+1,False)])
    # Original is still running at the cutoff. Its first copy has failed.
    pair(392,0,0,6,.5,[(0,False),(789,True)])
    n=32
    def log(t,root,slot,s,b,m,lane):
        w=b*(.5 if slot==0 else 1.125)
        return [(t-1)*n+lane,root,slot,s,w,w,m]
    raw=np.array([
        log(18,n+4,1,1,.5,0,6),
        log(19,1,0,1,.25,1,1),  # lane 1 used again after its original ended
        log(19,2,0,1,.25,0,5),
        log(21,n+4,1,1,.25,0,4),
        log(351,n+4,1,0,.25,1,7),  # an admitted timeout cannot count as safety
        log(394,386*n+9,0,1,.5,1,10),
        log(398,397*n+11,0,1,2,1,11),  # low partner excluded
    ],np.float64)
    def run(rows):
        return one(np.array(x,np.float32),np.array(ends),np.array(safe),np.array(slots),
                   400,rows,np.array([.5,1.125]),n)
    r=run(raw)
    assert r['draw_roots']==2 and r['colliding_roots']==2
    a,b,c=r['all'].values()
    assert [d['paths'] for d in (a,b,c)]==[4,4,3]
    assert [d['safety'] for d in (a,b,c)]==[1,3,1]
    assert [d['new_roots'] for d in (a,b,c)]==[1,2,1]
    assert [d['draw_lower'] for d in (a,b,c)]==[0,1,0]
    assert [d['draw_upper'] for d in (a,b,c)]==[0,2,1]
    assert a['steps']==6+6+13+8 and c['steps']==3+4+335 and c['timeout']==1
    assert b['source_success']==c['source_success']==1 and b['source_active']==1
    assert [k['new_roots'] for k in r['mature'].values()]==[1,1,1]
    assert sum(k['still_active'] for k in r['mature'].values())==0
    # Both collision candidates admitted makes both bounds exact.
    both=raw.copy()
    both[2,6]=1
    t=run(both)['all']
    assert all(k['draw_lower']==k['draw_upper'] for k in t.values())
    assert t['later_copy']['draw_lower']==1
    for index,col,delta in [(1,0,n),(1,1,n),(4,3,1),(4,4,.125*1.125),(5,2,1)]:
        broken=raw.copy()
        broken[index,col]+=delta
        try:
            run(broken)
        except AssertionError:
            continue
        raise AssertionError('Incompatible ledgers accepted')


if __name__=='__main__':
    test()
    print('PASS')
