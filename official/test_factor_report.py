"""Numerical signs, first-done labels, empty sets, interactions and common resampling."""
import numpy as np
from factor_analysis import estimate,paired
from factor_report import classify,desc


def run():
    x=np.array([10.,50.,2.,1.,1.,2.,3.,8.,8.,9.,11.,19.])
    base,v=estimate(x)
    a=(10+x[2:7])*(50-x[7:])-500
    assert base==500 and np.array_equal(v[:5],a)
    assert v[9]==a[4]-a[2]-a[3]+a[1]
    assert v[5]+v[9]==v[6] and v[7]+v[9]==v[8]
    rng=np.random.default_rng(762)
    raw=x+rng.random((4,16,12))
    r=paired(raw,300)
    assert r['defined'] and r['family']==60
    agg=r['comparisons']['all']
    den,b=estimate(raw.mean((0,1)))
    assert abs(agg['joint']['net']-b[4]/den)<1.e-12
    assert abs(agg['interaction']['net']-b[9]/den)<1.e-12
    raw[...,1]=-10
    assert not paired(raw,100)['defined']
    flags=np.zeros((3,2,5),bool)
    flags[:,:,3]=True
    flags[0,0,4]=True
    flags[1,0,1]=True
    flags[2,0,0]=True
    flags[2,1,3]=False
    flags[2,1,4]=True
    z,b,t=classify(flags)
    assert z.tolist()==[0,1,2] and b.tolist()==[0,1,1] and t.tolist()==[0,0,1]
    y=np.c_[[0,1,4],[1.,1.5,.5],[1,2,5],[7,-2,10],z,b,t,[1,2,3],[1,2,3]]
    summary=desc([(y,np.ones((3,5),bool),3),(y[:0],np.zeros((0,5),bool),0)])
    assert summary['per_group']==3 and summary['zero']==1
    assert summary['groups']['random']['per_step']==15/8.
    assert summary['groups']['joint']['end']['one_failure']['per_step']==-1
    print('factorial signs, paired draws, unbounded changes, flags and empty support passed')


if __name__=='__main__':
    run()
