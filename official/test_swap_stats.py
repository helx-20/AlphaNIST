"""Exercise both attribution orders, including an interaction with zero total net."""
from itertools import product
import numpy as np
from swap_stats import analyze,variants,expand


def test():
    for b,m,s,t in product((0,1),repeat=4):
        r=expand(m-b,s-b,t-b)
        assert r['interaction']==t-m-s+b
        assert r['mean_last']==t-s and r['scale_last']==t-m
        assert r['mean_avg']+r['scale_avg']==t-b
        assert r['scale_first']+r['mean_last']==t-b
        assert r['mean_first']+r['scale_last']==t-b
    assert sorted(variants('all'))==sorted(v for tag in ('114o','114z','114d','120o','120d') for v in variants(tag))
    assert len(variants('all'))==15 and len(variants('114'))==9 and len(variants('120'))==6
    rng=np.random.default_rng(9425)
    shape=(5,5,4096)
    slots=np.arange(102400).reshape(shape)%7506
    def draw():
        return rng.choice([0,1,2],p=[.984,.014,.002],size=shape)
    base=draw()
    groups={n:{c:draw() for c in ('mean','scale','new')} for n in variants('all')}
    first=variants('all')[0]
    groups[first]['new']=base.copy()
    z=analyze(slots,base,groups,100)
    assert z['stats']['family']==120
    q=z['stats']['items']
    assert q[first+'_total']['joint'] is None
    for n,g in groups.items():
        b,m,s,t=(int((a==0).sum()) for a in [base,g['mean'],g['scale'],g['new']])
        assert abs(q[n+'_mean_avg']['pp']*2048-(m-b+t-s))<1.e-6
        assert abs(q[n+'_scale_avg']['pp']*2048-(s-b+t-m))<1.e-6
        assert abs(q[n+'_interaction']['pp']*1024-(t-m-s+b))<1.e-6
    print('SWAP_STATS_OK')


if __name__=='__main__':test()
