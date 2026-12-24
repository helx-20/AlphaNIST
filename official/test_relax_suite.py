"""Check the C/D locks, stream lengths and correlated task and outcome resampling."""
import numpy as np
import torch
from relax_stream import common
from relax_suite import effects,ORDER,ORIGINS,check_pair,STANDARD,TRAIN
from score_bands import sample
from test_finish_build import rejects


def test():
    slots=np.tile(np.arange(40)//2,(5,5,1))
    c=np.zeros_like(slots)
    d=c.copy()
    c[:,0,:5]=1
    c[:,1,:2]=2
    d[:,4,:4]=2
    d[:,3,2:4]=1
    panel={name:(y,np.where(y==2,375,97)) for name,y in zip(ORDER,(c,d,d,c),strict=True)}
    result=effects(panel,slots,300)
    a,b,m=[result['contrasts'][k] for k in (*ORIGINS,'mean')]
    assert a['clean']['net']==5 and a['clean']['wins']==35 and a['clean']['losses']==30
    assert a['safety']['net']==15 and a['timeout']['net']==-10
    assert a['clean']['by_task']==[25,10,0,-10,-20]
    assert a['clean']['other_four_pp']==-2.5 and b['clean']['pp']==-.5
    for z in m.values():
        assert z['net']==0 and z['interval']==z['other_four_interval']==[0.,0.]
        assert np.array_equal(z['task_intervals'],np.zeros((2,5)))
    delta=(d==0).astype(float)-(c==0)
    want=sample(delta[...,None],slots,300)[:,0]*100
    np.testing.assert_allclose(a['clean']['interval'],np.quantile(want,[.025,.975]),rtol=0,atol=1.e-10)
    x=delta.copy()
    x[:,0]=0
    other=sample(x[...,None],slots,300)[:,0]*125
    np.testing.assert_allclose(a['clean']['other_four_interval'],np.quantile(other,[.025,.975]),atol=1.e-10)
    y=dict(start='p',risk='r',table='t',classifier='k',anchors='a',initial='i',first='f',ratio='v',
           source='growplain',age=65000,method='finishpc',arm='tree',code=STANDARD,
           log=1,sha=1,pilot=1,audit=1)
    z=dict(y,code=TRAIN,method='finishpd',loss_rule='sqrt-split',log=2,sha=2,pilot=2,audit=2)
    check_pair(y,z)
    for k in y:
        rejects(check_pair,y,dict(z,**{k:y[k] if z[k]!=y[k] else 'bad'}))
    rejects(check_pair,y,dict(z,loss_rule='reference'))
    u=torch.arange(5000,dtype=torch.float64)/5000
    ids=torch.arange(5000)
    assert common((u,ids),(u[:4520],ids[:4520]))['common']==4520
    rejects(common,(u,ids),(u+1,ids))
    rejects(common,(u,ids),(u,ids.roll(1)))
    rejects(common,(u,ids),(u,ids[:4096]))
    print('paired D macro, four tasks, cross-parent cancellation, identity and tape guards passed')


if __name__=='__main__':
    test()
