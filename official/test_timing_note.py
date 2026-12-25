"""Check aggregate counts including an optimum leaving slots open despite full greedy use."""
from timing_note import summarize


def test():
    a=dict(cap=3,used=3,filled=2,deferred=2,under=0,g=15.,t=17.,f=19.,tf=17.,ff=18.,
           online=16.,early=-1.,last=2.)
    b=dict(cap=3,used=2,filled=3,deferred=3,under=1,g=19.,t=20.,f=21.,tf=19.,ff=19.,
           online=17.,early=-1.,last=-1.)
    z,c=summarize([a,b])
    assert c['saved']==c['extra']==c['full_to_open']==c['greedy_open']==c['optimal_open']==1
    assert z['used']==z['filled']==5 and z['f']-z['ff']==3
    for key,v in [('cap',2),('used',2),('tf',18),('online',12),('last',float('nan'))]:
        try:
            summarize([dict(a,**{key:v})])
        except AssertionError:
            continue
        raise AssertionError(key)


if __name__=='__main__':
    test()
    print("TIMING_NOTE_OK")
