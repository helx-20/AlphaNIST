"""Post hoc task differences. Use the original bank-by-task draws and leave the 47-item rule intact."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from sprint_panel import AGES,collect,PRIOR,label
from sprint_stats import design,METRICS
from rank_sensitivity import draw_by_task
from state_risk import digest

GROUPS=('gear','pin16','pin12','rod','rj45','pins','pins_minus_rj45','overall')
OUTCOMES=('clean','safety','timeout')
SCHEMA=np.vstack([np.eye(5),[0,.5,.5,0,0],[0,.5,.5,0,-1],np.full(5,.2)])
SIZES=[7474,7234,7457,7714,7651]


def effect(x):
    assert x.shape[-3:]==(5,3,8) and np.isfinite(x).all()
    np.testing.assert_allclose(x.sum(-2),0.,atol=1.e-12,rtol=0)
    z=np.einsum('ij,...jka->...ika',SCHEMA,x)
    np.testing.assert_allclose(z[...,6,:,:],z[...,5,:,:]-z[...,4,:,:],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(z[...,7,:,:],x.mean(-3),atol=1.e-12,rtol=1.e-12)
    y=z@design(8)[-3:].T
    np.testing.assert_allclose(y.sum(-2),0.,atol=1.e-12)
    return y


def compare(counts,rep):
    assert counts.shape==(5,3,8) and rep.shape[1:]==counts.shape and len(rep)>=100
    assert counts.dtype.kind=='i' and np.abs(counts).max()<=20480
    x=effect(counts*(100./20480))
    b=effect(rep)
    se=b.std(0,ddof=1)
    ok=se>1.e-11
    assert ok.any()
    crit=float(np.quantile((np.abs(b[:,ok]-x[ok])/se[ok]).max(1),.95))
    items={}
    for i,task in enumerate(GROUPS):
        for j,name in enumerate(OUTCOMES):
            for k,metric in enumerate(METRICS):
                est=float(x[i,j,k])
                e=float(se[i,j,k])
                key=f'{task}_{name}_{metric}'
                items[key]=dict(pp=est,se=e,joint=[est-e*crit,est+e*crit] if ok[i,j,k] else None)
    assert len(items)==72
    return dict(counts=counts.tolist(),groups=GROUPS,outcomes=OUTCOMES,measures=METRICS,
                family=len(items),draws=len(b),critical=crit,items=items)


def recover(panel,slots):
    assert slots.shape==(5,5,4096)
    n=[sum(len(np.unique(w)) for w in slots[:,t]) for t in range(5)]
    assert n==SIZES
    x={}
    for arm in ('sprint','plain'):
        z=np.stack([panel[arm,a][k] for k in OUTCOMES for a in AGES],-1).reshape(*slots.shape,3,8)
        assert z.dtype==np.bool_ and (z.sum(-2)==1).all()
        x[arm]=z.astype(np.int8)
    delta=x['sprint']-x['plain']
    assert not delta.sum(-2).any()
    counts=delta.sum((0,2))
    samples=draw_by_task(delta.reshape(*slots.shape,24),slots,5000).reshape(5,5000,3,8)
    return dict(seed=7341,slots=n,**compare(counts,samples.swapaxes(0,1)))


def check(v,base):
    assert base['ages']==list(AGES) and base['stats']['family']==47 and v['family']==72
    assert v['draws']==base['stats']['draws']==5000 and v['seed']==base['stats']['seed']==7341
    assert v['slots']==SIZES and tuple(v['groups'])==GROUPS and tuple(v['outcomes'])==OUTCOMES
    assert tuple(v['measures'])==METRICS and np.isfinite(v['critical']) and v['critical']>0.
    c=np.asarray(v['counts'])
    assert c.shape==(5,3,8) and c.dtype.kind=='i'
    for i,a in enumerate(AGES):
        for k,name in enumerate(OUTCOMES):
            q=base['pairs']['sprint_plain'][str(a)][name]
            np.testing.assert_array_equal(c[:,k,i],q['by_task'])
            assert c[:,k,i].sum()==q['net']
            col='by_task' if name=='clean' else name
            row=lambda arm:np.array(base['totals'][label(arm,a)][col])
            np.testing.assert_array_equal(c[:,k,i],row('sprint')-row('plain'))
    for key in METRICS:
        orig=base['stats']['items']['sprint_plain_'+key]
        item=v['items']['overall_clean_'+key]
        for k in ('pp','se'):
            np.testing.assert_allclose(orig[k],item[k],atol=1.e-11,rtol=1.e-10)
    assert len(v['items'])==v['family']
    vals=effect(c*(100./20480))
    for i,task in enumerate(GROUPS):
        for j,name in enumerate(OUTCOMES):
            for k,metric in enumerate(METRICS):
                row=v['items'][f'{task}_{name}_{metric}']
                assert np.isfinite(row['se']) and row['se']>=0.
                np.testing.assert_allclose(row['pp'],vals[i,j,k],rtol=0,atol=1.e-12)
                if row['se']<=1.e-11:
                    assert row['joint'] is None
                else:
                    r=v['critical']*row['se']
                    np.testing.assert_allclose(row['joint'],row['pp']+np.array([-r,r]),atol=1.e-12)


def run(root):
    f=Path('sprintFull80.json')
    d=json.loads(f.read_bytes())
    fresh,panel,slots=collect(root,AGES)
    fresh['files']['sprintPrecision76.json']=PRIOR
    assert json.loads(json.dumps(fresh,allow_nan=False))=={k:v for k,v in d.items() if k not in ('pairs','stats')}
    v=dict(source=digest(f),**recover(panel,slots))
    check(v,d)
    return v


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
