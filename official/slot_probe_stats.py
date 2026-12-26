"""Two paired interval families, with the earlier 25-stratum bootstrap as a control."""
from itertools import product
import numpy as np
from rank_sensitivity import draw_by_task
from probe_stats import intervals,AGES,RESULTS

TABLES=('fixed','dynamic')
GROUPS=('overall','rj45')
LEVELS=('native','scaled','interaction')
ARMS=('plain','split')
ORDER=tuple(product(TABLES,LEVELS[:2],ARMS,AGES))
PRIMARY=tuple(f'fixed_{g}_{l}' for g in GROUPS for l in LEVELS[1:])
BRIDGE=tuple('change_'+g for g in GROUPS)
PRIOR=tuple(x.replace('fixed_','dynamic_') for x in PRIMARY)


def curves(y):
    """Each input row holds the five task percentages for 64 policies."""
    assert y.shape[-2:]==(5,64) and np.isfinite(y).all()
    x=y.reshape(*y.shape[:-1],2,2,2,8)
    ans={}
    for g,v in zip(GROUPS,(x.mean(-5),x[...,4,:,:,:,:]),strict=True):
        for j,table in enumerate(TABLES):
            d=v[...,j,:,1,:]-v[...,j,:,0,:]
            ans[f'{table}_{g}_native']=d[...,0,:]
            ans[f'{table}_{g}_scaled']=d[...,1,:]
            ans[f'{table}_{g}_interaction']=d[...,1,:]-d[...,0,:]
        ans['change_'+g]=ans['fixed_'+g+'_interaction']-ans['dynamic_'+g+'_interaction']
    assert len(ans)==14
    return ans


def seven(lines):
    return {k:z[...,:7].mean(-1) for k,z in lines.items()}


def recover(family,original):
    assert family['family']==original['family']==4
    assert set(family['items'])==set(PRIOR)
    names={u:f"{u.split('_')[1]}_sprint_plain_{u.split('_')[2]}_first7" for u in PRIOR}
    assert set(original['items'])==set(names.values())
    np.testing.assert_allclose(family['critical'],original['critical'],atol=1e-9,rtol=0)
    for k,n in names.items():
        v,y=family['items'][k],original['items'][n]
        assert v['direction']==y['direction']
        for key in ('pp','se','joint'):
            np.testing.assert_allclose(v[key],y[key],atol=1e-9,rtol=0)


def analyze(raw,slots,original,reps=5000):
    assert slots.shape==(5,5,4096) and slots.dtype.kind in 'iu'
    assert len(raw)==64 and set(raw)==set(ORDER)
    data=[np.stack([raw[k][out] for k in ORDER],axis=-1) for out in RESULTS]
    assert all(z.dtype==np.bool_ and z.shape==slots.shape+(64,) for z in data)
    assert (np.add.reduce(data,dtype=np.int8)==1).all()
    counts=np.stack([z.sum((0,2)) for z in data])
    assert counts.shape==(3,5,64) and (counts.sum(0)==20480).all()
    lines=curves(counts[0]*(100./20480))
    x=seven(lines)
    y=seven(curves(draw_by_task(data[0],slots,reps).transpose(1,0,2)))
    prior=intervals(x,y,PRIOR)
    recover(prior,original)
    overview={k:dict(series=v.tolist(),first7=float(x[k]),mean=float(v.mean())) for k,v in lines.items()}
    return dict(seed=7341,draws=reps,strata=25,order=ORDER,outcomes=RESULTS,counts=counts.tolist(),
                overview=overview,prior=prior,primary=intervals(x,y,PRIMARY),bridge=intervals(x,y,BRIDGE))
