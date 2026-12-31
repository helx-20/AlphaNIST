"""Enumeration and CPU Warp tests for mechanical clocks and equal-arm accounting."""
from pathlib import Path
import numpy as np
from dt_review import RUN,AUDIT,BASE,digest,PINS
from dt_replay import args,parameters,code_for
from dt_stats import stats,CELLS,REVIEW
from dt_counter import install


def test_clock():
    for k in CELLS:
        class Pipeline:
            device='cpu'
            def collide(self,*a,**kw):
                return 29
        class Operations:
            def create_collision_pipeline(self,**kw):
                return Pipeline()
            def step(self,*a,**kw):
                return 19
        n,q=parameters(k)
        stride=q or n
        interval=.01*stride/n
        install(Operations,n,interval)
        engine=Operations()
        p=engine.create_collision_pipeline()
        for j in range(4*n):
            if j%stride==0:
                assert p.collide(dt=interval)==29
            assert engine.step(None,None,None,None,.01/n,observables=None)==19
        a=4 if k in 'abc' else 16
        assert engine._clock_counts.numpy().tolist()==[a,4*n,0,0]
        p.collide(dt=.03)
        engine.step(dt=.08)
        assert engine._clock_counts.numpy().tolist()==[a,4*n,1,1]
        for rep in '12':
            assert args(Path('case120dt/formal'+k+rep+'a.pt'))==('formal',k,rep,'a')


def test_pairing():
    gen=np.random.default_rng(1239881)
    for n in (9,26,29):
        for _ in range(50):
            a={k:gen.integers(0,110,(2,n,10,8)).astype(float) for k in CELLS}
            z=stats(a)
            for k,r in z['cells'].items():
                m=a[k][:,:,3]>50
                expected=[sum(len(set(v))==2 for v in rows) for rows in m]
                assert np.array_equal(r['lanes'],expected)
                assert r['repeat']['flip']==(m[0]!=m[1]).sum()
                assert r['grid']['flip']==(m!=(a[k][:,:,8]>50)).sum()/2
            for key,v in z['comparisons'].items():
                x,y=[a[k][:,:,3] for k in key]
                m=np.stack([t-s for s in x for t in y])
                flip=[(s>50)!=(t>50) for s in x for t in y]
                assert np.median(np.abs(m))==v['median']
                assert np.quantile(np.abs(m),.9)==v['p90']
                assert sum(p.sum() for p in flip)/4==v['flip']
                assert v['second']-v['first']==v['on']-v['off']


def test_inputs():
    assert digest(BASE/'root_check.py')==AUDIT and digest(BASE/'dt_replay.py')==RUN
    assert digest(BASE/'dt_review.py')==REVIEW and all(digest(BASE/k)==v for k,v in PINS.items())
    compile(code_for((BASE/'evaluate.py').read_text()),'probe','exec')


if __name__=='__main__':
    test_inputs()
    test_clock()
    test_pairing()
    print('Verified 6 Warp clocks, 12 launch names and 1050 crossed comparisons')
