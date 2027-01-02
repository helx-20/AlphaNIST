"""Validate high-start allocation summaries without using the evaluation lanes."""
from math import isclose
import numpy as np
from native_scale import ARMS,LAUNCH,FULL,CATALOG,ORIGINAL


def allocation(r,v,updates=7000):
    ranks,method,sha,_=ARMS[v]
    steps=updates*ranks*131072
    assert updates in (8,7000)
    assert r['updates']==updates and r['steps']==steps and r['screen']==FULL
    assert r['bank']==CATALOG and r['parent']==ORIGINAL and r['score']=='-'
    assert r['method']==method and r['code']==sha and r['run']==f'Clean{method.capitalize()}{v}GrowplainS96U{updates}'
    assert updates==8 or r['sha_launch']==LAUNCH[v]
    assert r['checkpoint']['adam']==(113001+updates)*20 and r['checkpoint']['iteration']==113000+updates
    assert set(r['seeds'])==set(r['streams'])==set(map(str,range(96,96+ranks)))
    w=list(r['seeds'].values())
    assert all(x['mask_hits']==0 and x['min_weight']==x['max_weight']==1 for x in w)
    n,t,f=np.asarray([x['counts'][:3] for x in w],dtype=np.int64).sum(0)
    assert n==steps and n>t>=f>0
    primary=dict(steps=n,finished=t,failures=f,sha=r['checkpoint']['sha'])
    c=r['conditional']
    if method=='base':
        assert v=='bn' and c['applied'] is False
        return primary
    assert c['updates']==updates and c['ranks']==ranks and c['rollout_rows']==131072*ranks
    assert c['batch_rows']==65536 and c['error_max']<=2.e-7 and c['upper'][3]<1.e-17
    assert sum(c['shifts'])==updates*ranks
    u,y,e=map(lambda k:np.array(c[k]),('uses','failures','energy'))
    assert u.shape==y.shape==e.shape==(20,) and (u>=y).all() and (y>=0).all() and (e>=0).all()
    assert np.isfinite(e).all() and e.sum()>0 and u.sum()==n and y.sum()==f
    assert u@np.arange(1,21)==updates*20*65536
    assert np.array_equal(y,np.sum([x['failure_multiplicity'] for x in w],0))
    assert y@np.arange(1,21)==sum(x['failure_draws'] for x in w)
    for x in w:
        assert x['unique_rows']==updates*131072 and x['counts'][2]==x['weighted_failures']
        assert isclose(x['weighted_failures'],x['sampled_weighted_failures'],rel_tol=2.e-7)
    if v=='gdna':
        assert u[1]==u[2]==n//2
    blocks=c['blocks']
    assert [(b['start'],b['end']) for b in blocks]==[(i+1,min(i+100,updates)) for i in range(0,updates,100)]
    for k,m in [('bound','upper'),('reference','uniform_bracket')]:
        np.testing.assert_allclose(np.mean([x[k] for x in blocks],0),c[m],rtol=1.e-8,atol=1.e-15)
    l,h=c['uniform_bracket']
    assert h>=l>0 and isclose(c['reduction_lower'],1-c['upper'][0]/l)
    return dict(primary,forced=u[-1]/n,mass=e[-1]/e.sum(),forced_failure=y[-1]/f,
                low=l,high=c['upper'][0],saved=c['reduction_lower'],
                early=1-blocks[0]['bound'][0]/blocks[0]['reference'][0],
                late=1-blocks[-1]['bound'][0]/blocks[-1]['reference'][0])
