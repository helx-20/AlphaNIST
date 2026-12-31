"""Check the twenty prespecified paired contrasts and recompute every draw directly."""
import numpy as np
from center_path_panel import CARDS,SEEDS,ARMS,AGES
from center_path_source import key,parse,device
from center_path_stats import analyze,contrast,draw_by_task,SEED,CONTRASTS


def reject(fn,*args):
    try:fn(*args)
    except AssertionError:return
    raise AssertionError('accepted invalid case')


def test():
    for m in ARMS.values():
        for a in AGES:
            n=key(86,m,a)
            assert parse(n)==(86,m,a)
            assert [device(n,s) for s in SEEDS]==CARDS
    for n in ('y88keepwm87','i88keepwm86','i88keeprm89','i88stickwr88','i88stickrw88r','i88wpick87'):
        reject(parse,n)
    ix=np.broadcast_to(np.array([0,0,1,2,2,2,3,3,4,4]),(5,5,10))
    y=np.random.default_rng(118).integers(0,3,size=(*ix.shape,2,4))
    d=analyze(y,ix,100)
    assert d['slots']==125 and d['family']==20
    for k,meas in [('success87',y[...,0,:]==0),('success88',y[...,1,:]==0),
                   ('success',y==0),('safety',y!=1),('timeout',y!=2)]:
        for name,axis in zip(CONTRASTS,[[-1,1,0,0],[0,0,-1,1],[-.5,.5,-.5,.5],[-1,1,1,-1]],strict=True):
            want=(meas@np.array(axis)).mean()*100.
            np.testing.assert_allclose(d['items'][k+'_'+name]['pp'],want,atol=1.e-11)
    z=(y[...,None]==np.arange(3)).reshape(*ix.shape,24)
    actual=draw_by_task(z,ix,100,SEED)
    check=np.zeros_like(actual)
    rng=np.random.default_rng(SEED)
    for b in range(5):
        for t in range(5):
            for i,r in enumerate(rng.integers(0,5,size=(100,5))):
                idx=np.concatenate([np.flatnonzero(ix[b,t]==j) for j in r])
                check[t,i]+=z[b,t,idx].mean(0)*20.
    np.testing.assert_allclose(check,actual,atol=1.e-11)
    zero=analyze(np.zeros_like(y),ix,100)
    assert zero['critical'] is None and not zero['main'] and not zero['both']
    reject(analyze,y+1,ix,100)
    reject(contrast,np.zeros(23))
    print('8 labels, 20 matched contrasts, 100 explicit draws, undefined intervals and invalid cases passed')


if __name__=='__main__':
    test()
