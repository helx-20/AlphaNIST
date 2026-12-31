"""Check clock alignment, conditional auxiliary fits and proposal identities without a simulator."""
from itertools import product
import json
import numpy as np
import torch
from peak_capture import schedule,T,LANES
from peak_labels import extract
from peak_head import fit,objective,scores
from peak_panel import stats,efficiency,proposal,band,value


def test_frames():
    # Overlap at the horizon is a failure, a multi-sample peak may cross a command but never a reset.
    n=torch.tensor([2,1,2,1,350,350])
    y=torch.zeros(6,6,dtype=torch.bool)
    y[:4,4]=True
    y[3,2]=True
    y[4:,5]=True
    y[5,4]=True
    z=torch.zeros((int(n.sum()),32))
    z[0,3:5]=51.
    z[1,-1]=50.
    z[2,0]=51.
    z[4,-1]=50.
    z[5,-1]=52.
    z[6,0]=52.
    v=dict(length=n,y=y,samples=z,final=z[:,-1])
    r,e=extract(v,np.arange(6)%5)
    assert e==0 and r['y'].tolist()==[0,0,0,1,2,0]
    assert r['run'].tolist()==[True,False,False,False,False,False]
    assert r['any'].tolist()==[True,True,False,True,True,False]
    for i in (0,5):
        vv=v.copy()
        vv['final']=v['final'].clone()
        vv['final'][i]+=55
        try:
            extract(vv,np.arange(6)%5)
        except AssertionError:
            continue
        raise AssertionError('accepted shifted readout')
    cells=torch.arange(262144)%35
    x,_=schedule(cells,'formal')
    assert x.shape==(96,LANES)
    assert torch.equal(x,schedule(cells,'formal')[0])
    assert not torch.equal(x[:2],schedule(cells,'pilot')[0])


def test_fit():
    rng=np.random.default_rng(15853)
    for j in (2,3):
        z=torch.from_numpy(rng.normal(size=(83,j)))
        x=torch.from_numpy(rng.normal(size=(83,6)))
        y=torch.from_numpy(rng.integers(0,j,size=83))
        v=rng.normal(size=6*(j-1))
        _,d=objective(v,x,z,y)
        eps=1.e-5
        for a,g in zip(np.eye(len(v)),d,strict=True):
            finite=(objective(v+a*eps,x,z,y)[0]-objective(v-a*eps,x,z,y)[0])/(2*eps)
            assert abs(finite-g)<1.e-8
    h=torch.from_numpy(rng.normal(size=(500,13)))
    z=torch.from_numpy(rng.normal(size=(500,3)))
    y=rng.choice([0,1,2],size=len(h),p=[.80,.15,.05])
    r=rng.random(len(h))
    c=dict(y=y,any=r<.42,run=r<.21,contact=y==1,n=rng.integers(1,200,len(h)),task=np.arange(len(h))//100)
    w,d=fit(h,z,c)
    s=scores(h,z,w)
    c2=dict(c,any=c['run'],run=c['run'])
    w2,d2=fit(h,z,c2)
    assert torch.equal(w['bad'],w2['bad']) and torch.equal(w['run'],w2['run'])
    assert torch.equal(w2['any'],w2['run'])
    assert d['any']['n']==int((y==0).sum())
    for k in ('any','run'):
        assert (s['half_'+k]>=s['base']).all()
        np.testing.assert_allclose(s['half_'+k],.5*(s['base']+s['union_'+k]))
    data=stats(s,c,np.arange(len(y)),c['task'],2112)
    json.dumps(value(data),sort_keys=True,allow_nan=False)
    for k in s:
        q=data['methods'][k]
        assert abs(q['table'][-1]['mass']-50)<1e-8 and q['proposal']['max_w']<=2.
    b=np.ones_like(r)
    out=efficiency(c['task'],b,c)
    assert abs(out['failure']['ratio']-1)<1e-12
    for _ in range(100):
        u=rng.random(len(b))
        p,q,w=proposal(c['task'],u)
        v=efficiency(c['task'],u,c)
        m=(y!=0)
        np.testing.assert_allclose(q@(w*m),p@m)
        np.testing.assert_allclose(v['failure']['variance'],q@((w*m-p@m)**2))


def test_band():
    z=np.array([[1,.3,0,0],[.1,.1,0,0],[0,0,.2,0],[.3,.3,0,0],[.8,1,.5,0]])
    unit=np.array([1,1,2,4,5])
    group=np.array([1,1,1,2,2])
    a=band(z,unit,group,171,20000)
    u=np.array([z[unit==k].sum(0) for k in np.unique(unit)])
    full=np.array([u[list(i)].sum(0) for i in product([0,1],[0,1],[2,3],[2,3])])
    np.testing.assert_allclose([v['se'] for v in a['items'].values()],full.std(0),atol=1.e-13)
    assert not list(a['items'].values())[-1]['variable']


if __name__=='__main__':
    torch.set_num_threads(1)
    test_frames()
    test_fit()
    test_band()
    print('Schedule, flags, threshold, 18 derivatives, 100 laws, shared head and 16 cluster resamples passed')
