"""Verify clocks 2, 4, 6, 8, the remaining horizon, ties, empty groups and launch order."""
import numpy as np
from return_window import detail,summarize,refine
from return_predict import classify,panel


def main():
    times=np.arange(1,11)
    one=np.ones_like(times)
    got=detail(one,times,100*one)
    assert got.tolist()==[1,1,2,2,3,3,4,4,5,5]
    assert detail(np.array([1,2,0]),np.array([8,8,8]),np.array([342]*3)).tolist()==[4,6,0]
    for result,duration,age in [(2,7,342),(1,9,342),(0,0,100),(3,1,100),(0,1,343)]:
        try:
            detail(*(np.array([v]) for v in (result,duration,age)))
        except AssertionError:
            continue
        raise AssertionError('bad trajectory accepted')
    # The two earliest launches close out of order; the same-tick launch must be ignored.
    slot=np.array([0,1,0,1,1,0,0,0,1,1,0])
    d=dict(id=slot,write=np.arange(3),task=np.array([1,2,2]),prior=np.array([342,13,10]),
           coins=np.array([1,1,1,1,1,1,0,1,1,1,1],dtype=bool),
           draw=np.array([4,5,6,7,10,12,13,14,16,16,17]),
           y=np.array([2,0,0,0,1,1,0,1,1,0,0]))
    finish=np.array([12,10,11,8,14,13,20,25,59,18])
    r=classify(d,finish)
    ix,q,lab=refine(d,finish,r)
    assert r['cls'].tolist()==[1,0] and ix.tolist()==[0,1]
    assert q.tolist()==[[3,0],[5,0]] and len(lab)==10
    out=summarize(d,finish,r,panel(r))
    assert out['pairs'][0]['pairs'][5][0]==1 and out['pairs'][1]['pairs'][3][0]==1
    assert out['pairs'][1]['offer'][0][0]==1
    assert not np.any(out['pairs'][2]['pairs'])
    d['coins'][7:]=False
    ready=finish[:6]
    r=classify(d,ready)
    assert refine(d,ready,r)[1].shape==(0,2)
    assert sum(summarize(d,ready,r,panel(r))['retry_rows'])==6
    print('return timing and excluded ties ok')


if __name__=='__main__':
    main()
