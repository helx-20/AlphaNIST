"""Directional, pairing, family and common-origin guards. CPU only."""
import copy
import numpy as np
from renew_stats import contrasts,intervals,analyze,AGES,ARMS
from renew_report import label,check_sources,pair
from long_panel import indicators


def rejected(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('missed bad input')


def run():
    x=np.array([[0,0,0,0],[1,2,3,4],[2,2,2,2]])
    z=contrasts(x)
    np.testing.assert_allclose(z[0],[1,2,3,4,2.5,1,2])
    np.testing.assert_allclose(z[1],[2,2,2,2,2,2/3.,0])
    np.testing.assert_allclose(z[2],z[1]-z[0],atol=1.e-12)
    np.testing.assert_allclose(contrasts(x+[5,2,-2,1]),z)
    r=np.random.default_rng(714)
    boot=r.normal(size=(400,3,7))+z
    q,se,lo,hi,band=intervals(z,boot)
    np.testing.assert_allclose(lo+hi,2*z)
    val=np.max([abs(boot[:,i,j]-z[i,j])/np.std(boot[:,i,j],ddof=1)
                for i in range(3) for j in range(7)],axis=0)
    assert abs(np.percentile(val,95)-q)<1.e-12
    np.testing.assert_allclose(se*q,hi-z)
    rejected(lambda:intervals(z,np.broadcast_to(z,(100,3,7))))
    y=r.uniform(size=(5,5,96,3,4))<.65
    slots=np.broadcast_to(np.arange(96)//3,(5,5,96))
    out=analyze(y,slots,300)
    assert out['family']==21 and len(out['comparisons'])==3
    from renew_stats import PRICE,pair_keys
    assert pair_keys(PRICE)==(('head','plain'),('price','plain'),('price','head'))
    alt=analyze(y,slots,300,arms=PRICE)
    assert list(alt['comparisons'])==['head_minus_plain','price_minus_plain','price_minus_head']
    assert alt['arms']==list(PRICE) and list(alt['comparisons'].values())==list(out['comparisons'].values())
    rejected(lambda:pair_keys(('plain','price','head')))
    ideal=contrasts(y.mean(axis=(0,1,2))*100.)
    for i,item in enumerate(out['comparisons'].values()):
        s=item['stats']
        np.testing.assert_allclose([s[k]['pp'] for k in out['labels']],ideal[i])
        np.testing.assert_allclose(s['endpoint_per_thousand']['joint'],np.array(s['76']['joint'])/4.)
        assert abs(s['endpoint_per_thousand']['pp']-ideal[i,3]/4.)<1.e-12
    y1=indicators(np.array([[[0,0,0,1]]]),np.full((1,1,4),375))
    y2=indicators(np.array([[[0,2,1,0]]]),np.full((1,1,4),375))
    row=pair(y1,y2)
    assert row['clean']['net']==1 and row['clean']['increases']==2 and row['clean']['decreases']==1
    assert row['safety']['net']==0 and row['timeout']['net']==-1
    train={label(m,a):dict(sha=label(m,a),parent='x',receipt='y',first=['a','b'],initial=['c','d'],
           age=a*1000,entropy_on=(a-72)*1000,entropy_off=0,rule=m,limit=20,
           changes=[dict(at=k) for k in (64000,128000) if k<=(a-72)*32000]) for a in AGES for m in ARMS}
    check_sources(train,ARMS,AGES)
    for key in ('first','initial','age','sha','limit','rule','parent','receipt','entropy_on','entropy_off','changes'):
        bad=copy.deepcopy(train)
        bad[label('head',75)][key]=label('plain',75) if key=='sha' else ([] if key=='changes' else 'changed')
        rejected(lambda:check_sources(bad,ARMS,AGES))
    rejected(lambda:check_sources(train,ARMS,AGES[::-1]))
    print('renew_report ok')


if __name__=='__main__':
    run()
