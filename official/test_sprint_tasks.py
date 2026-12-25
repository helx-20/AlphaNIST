"""Validate task pooling against the original bank draws and direct unweighted regressions."""
import numpy as np
from sprint_tasks import effect,compare,check,AGES,GROUPS,OUTCOMES,METRICS,label,SIZES
import copy


def test():
    rng=np.random.default_rng(21632)
    counts=rng.integers(-50,51,size=(5,3,8))
    counts[:,0]=-counts[:,1:].sum(1)
    step=rng.normal(size=(5000,5,3,8))
    step[:,:,0]=-step[:,:,1:].sum(2)
    z=compare(counts,counts[None]*(100./20480)+step)
    y=counts*(100./20480)
    ref=y[1:3].mean(0)-y[4]
    for j,col in enumerate(OUTCOMES):
        a,b=np.polyfit(np.arange(73,81),ref[j],1)
        for k,u in enumerate([ref[j].mean(),a,ref[j,4:].mean()-ref[j,:4].mean()]):
            v=z['items'][f'pins_minus_rj45_{col}_{METRICS[k]}']
            np.testing.assert_allclose(v['pp'],u,atol=1.e-12)
    b=dict(ages=list(AGES),stats=dict(family=47,draws=5000,seed=7341,items={}),totals={},pairs={'sprint_plain':{}})
    for key in METRICS:
        b['stats']['items']['sprint_plain_'+key]=z['items']['overall_clean_'+key].copy()
    for i,a in enumerate(AGES):
        row=b['pairs']['sprint_plain'][str(a)]={}
        l=b['totals'][label('sprint',a)]={}
        r=b['totals'][label('plain',a)]={}
        for j,col in enumerate(OUTCOMES):
            x=counts[:,j,i]
            row[col]=dict(by_task=x.tolist(),net=int(x.sum()))
            k='by_task' if j==0 else col
            r[k]=[19480 if j==0 else 500]*5
            l[k]=(r[k]+x).tolist()
    z.update(seed=7341,slots=SIZES)
    check(z,b)
    for f in [lambda w:w['items']['pins_clean_mean'].update(pp=.1),
              lambda w:w['items']['rod_safety_slope']['joint'].__setitem__(1,3.),
              lambda w:w['counts'][3][0].reverse(),
              lambda w:w['items']['overall_clean_shift'].update(se=2.)]:
        alt=copy.deepcopy(z)
        f(alt)
        try:
            check(alt,b)
        except AssertionError:
            continue
        raise AssertionError('accepted edited task result')
    try:
        effect(np.ones((5,3,8)))
    except AssertionError:
        pass
    else:
        raise AssertionError('three outcomes do not close')
    fixed=counts[None]*(100./20480)+step
    fixed[:,0,0,:]=0.
    fixed[:,0,1:,:]=0.
    trial=compare(counts,fixed)
    assert trial['items']['gear_clean_shift']['joint'] is None
    print('SPRINT_TASKS_OK: 5 tasks, 3 outcomes, 8 points, 72 simultaneous intervals and corruption checks')


if __name__=='__main__':
    test()
