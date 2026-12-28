"""Before-coin reconstruction, tie handling, re-entry and censoring."""
import numpy as np
from return_reuse import eligible,stats


def test():
    at=[0,10,11,13,16,20,23,100,300,450,600,799]
    reset=np.array([[2*t+i,int(t>=600)] for t in at for i in (0,1)])
    def coins(k):
        return np.random.default_rng(907000+k).integers(0,2**32,size=len(reset)-2,dtype=np.uint32)<2**31
    seed=next(v for v in range(15000) if coins(v)[0] and coins(v)[2:4].all() and
              not coins(v)[8] and coins(v)[10] and coins(v)[16] and coins(v)[17])
    pick=coins(seed)
    sources=np.full((len(reset)-2,2),[-1,0])
    for j,(r,s) in enumerate(reset[2:]):
        if pick[j] and 11<=r//2<=23:
            sources[j]=(19,2)
        if pick[j] and r//2==450:
            sources[j]=(599,192)
    def bad(end,root,lane):
        return [2*end+lane,2*root+lane,0,1,1.,1.,0]
    # slot 0 at t=11 on both lanes is replayed. First replay fails but cannot seed another write.
    fails=np.array([bad(9,0,0),bad(9,0,1),bad(12,11,0),bad(22,20,0),bad(299,100,0)])
    def run(sources=sources):
        return eligible(reset,fails,sources,2,800,np.array([1,2]),seed)
    d=run()
    tm={}
    alt=eligible(reset,fails,sources,2,800,np.array([1,2]),seed,timeline=tm)
    assert all(np.array_equal(alt[k],d[k]) for k in d)
    assert tm==dict(first_permitted=11,first_offer=11,first_play=11,starts=24,eligible=12,
                    played=int(pick[2:12].sum()+pick[16:18].sum()))
    tm={}
    empty=eligible(reset,np.zeros((0,7)),np.tile([-1,0],(len(sources),1)),
                   2,800,np.array([1,2]),seed,timeline=tm)
    assert tm==dict(first_permitted=None,first_offer=None,first_play=None,starts=24,eligible=0,played=0)
    assert d['write'].tolist()==[19,599] and d['prior'].tolist()==[2,192]
    assert d['draw'].tolist()==[11,11,13,13,16,16,20,20,23,23,450,450]
    assert d['coins'].tolist()==np.r_[pick[2:12],pick[16:18]].tolist()
    q=stats(d)
    assert q['short']==1 and q['events']==4 and q['writes']==2
    assert q['all']['first_two_same_start_time']==q['all']['repeated']==2
    assert q['all']['first_two_changed']==q['all']['mixed']==1
    assert q['all']['first_two']==[[1,0,0],[1,0,0],[0,0,0]]
    assert np.array_equal(np.asarray(q['all']['coin_outcomes'])[:,1],[1,1])
    for i,entry in [(0,(19,2)),(2,(18,2)),(2,(-1,0)),(2,(19,1)),(10,(-1,0)),(16,(-1,0))]:
        wrong=sources.copy()
        wrong[i]=entry
        try:
            run(wrong)
        except AssertionError:
            continue
        raise AssertionError(i)
    print('PASS clock, equal-time tie, reset boundary, replay exclusion, first two outcomes, six corruptions')


if __name__=='__main__':
    test()
