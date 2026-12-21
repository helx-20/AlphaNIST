"""A faster average among successes can coexist with fewer early completions."""
import numpy as np
from light_timing import changes


def test():
    def v(row):
        return np.tile(row,(5,1))
    a,b=v([100,200,350,375,125,201]),v([101,200,375,100,110,199])
    u,w=v([1,1,1,0,0,1]),v([1,0,1,1,0,1])
    r=changes(a,b,u,w)
    m=r['all']
    assert m['both']==15 and m['faster']==5 and m['slower']==10
    assert m['mean_actions']==8.
    assert m['through']['100']==dict(gained=5,lost=5,pp=0.)
    assert m['through']['200']==dict(gained=10,lost=5,pp=100./6)
    assert m['through']['350']==dict(gained=5,lost=10,pp=-100./6)
    assert m['through']['375']==dict(gained=5,lost=5,pp=0.)
    assert r['tasks']['rj45']['both']==3
    r=changes(a,b,1-w,w)
    assert not r['all']['both'] and r['all']['mean_actions'] is None
    print('LIGHT_TIMING_OK')


if __name__=='__main__':
    test()
