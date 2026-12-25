"""Exploratory reallocation of measured branch counts across four one-shot ages."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from expand_stats import draw,joint,REPS,SEED

SOURCE="dd0ef513e50afee2005b84e8123e8dbb66d664e358b9dfb8cda5bf5157351d76"
AGES=("32","64","96","128")
NAMES=("1-24","25-48","49-96")
CAPS=(0,24,48,96)
PLANS=((48,48,48,48),(96,96,48,0),(96,48,24,24),(96,96,24,24))
POP=3840
PANELS=128
TOTAL=POP*PANELS*4


def load(path):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==SOURCE
    z=json.loads(b)
    assert z['n']==256 and z['mode']=='formal' and len(z['source'])==512
    assert [(x['index'],x['rank']) for x in z['source']]==[(k,r) for k in range(8000,8256) for r in (0,1)]
    assert min(x['eligible'] for x in z['source'])>=96
    a=np.asarray(z['measure'],float).reshape(2,32,4,12).transpose(0,2,1,3)
    assert np.isfinite(a).all()
    # Reconcile each age, increment, gradient metric and task, including the extra-step costs.
    dist=np.zeros((4,3,3,5))
    for i,t in enumerate(AGES):
        for j,name in enumerate(NAMES):
            row=z['by_age'][t][name]
            assert row['n']==PANELS*(CAPS[j+1]-CAPS[j])==sum(task['n'] for task in row['task'])
            for k,key in enumerate(('d','raw','linear')):
                dist[i,j,k,:]=[task[key] for task in row['task']]
                np.testing.assert_allclose(dist[i,j,k].sum(),row[key],rtol=1.e-10)
    np.testing.assert_allclose(dist.sum(-1).cumsum(1).transpose(0,2,1).reshape(4,9)/(POP*PANELS),
                               a.mean((0,2))[:,3:],rtol=1.e-10)
    return a,dist,z['stats']


def changes(y,plans=PLANS):
    """Return percentage changes using a common no-fork denominator for every plan."""
    assert y.shape[-2:]==(4,12) and np.isfinite(y).all()
    cv=y[...,:3].mean(-2)
    assert (cv>0.).all()
    # Shape (..., schedule, age, component). Components are D, G_raw, G_linear.
    paid=y[...,3:].reshape(*y.shape[:-1],3,3)
    zero=np.zeros_like(paid[...,:1])
    book=np.concatenate([zero,paid],-1)
    index=np.array([[CAPS.index(q) for q in row] for row in plans])
    selected=book[...,np.arange(4)[None,:],:,index]
    # Two separated advanced indices are promoted to the leading dimensions by NumPy.
    selected=np.moveaxis(selected,(0,1),(-3,-2))
    assert selected.shape==(*y.shape[:-2],len(plans),4,3)
    val=selected.mean(-2)
    c=cv[...,None,:1]
    v=cv[...,None,1:]
    d=val[...,:1]
    g=val[...,1:]
    assert (d>=0.).all()
    cost=100.*(d*v-(c+d)*g)/(c*v)
    return cost,selected,cv


def omit(a):
    # Remove one paired batch, equally weight each of the eight cohort x age strata.
    assert a.shape==(2,4,32,12)
    m=a.mean(2)
    points=np.broadcast_to(m.mean(0),(256,4,12)).copy()
    k,t,j=np.indices(a.shape[:-1]).reshape(3,-1)
    points[np.arange(256),t]+=(m[k,t]-a[k,t,j])/62.
    return points


def attribute(cv,selected,dist,plans=PLANS):
    """Exact midpoint decomposition by age and task, in % of unsplit cost-variance."""
    c,v=cv[0],cv[1:]
    take=np.asarray(plans)[:,:,None]>=np.asarray(CAPS[1:])
    bytask=np.einsum('paj,ajkt->patk',take,dist)/TOTAL
    np.testing.assert_allclose(bytask.sum(-2)*4,selected,rtol=1.e-10)
    mid=.5*(selected[1:]+selected[:1]).mean(1)[:,None,None,:]
    delta=bytask[1:]-bytask[:1]
    return 100.*((v-mid[...,1:])*delta[...,:1]-(c+mid[...,:1])*delta[...,1:])/(c*v)


def full_grid(x,r):
    # Simultaneous sensitivity for every possible 4^4 age-by-cap allocation vs all-48.
    from itertools import product
    grid=PLANS+tuple(row for row in product(CAPS,repeat=4) if row not in PLANS)
    assert len(set(grid))==len(grid)==256
    diff=lambda z:z[...,1:,:]-z[...,:1,:]
    p=diff(changes(x,grid)[0])
    b=np.concatenate([diff(changes(t,grid)[0]) for t in np.array_split(r,50)],0)
    band,k,constant=joint(p,b)
    assert not constant.any() and p.shape==(255,2)
    return p[:3],band[:3],k


def analyze(path):
    a,dist,prior=load(path)
    x,r=draw(a)
    np.testing.assert_allclose(x,prior['averages'],atol=1.e-12)
    assert prior['reps']==REPS and prior['seed']==SEED
    p,selected,cv=changes(x[:4])
    for j,key in enumerate(('raw','linear')):
        np.testing.assert_allclose(p[0,j],prior['rows']['all'][key]['top48']['value']*100.,rtol=1.e-10)
    delta=lambda z:z[...,1:,:]-z[...,:1,:]
    q=delta(p)
    rb=delta(changes(r[:,:4])[0])
    band,k,inactive=joint(q,rb)
    assert not inactive.any() and q.shape==(3,2)
    p3,band510,k510=full_grid(x[:4],r[:,:4])
    np.testing.assert_allclose(p3,q,atol=1.e-12)
    assert k510>=k
    jk=delta(changes(omit(a))[0])
    dec=attribute(cv,selected,dist)
    np.testing.assert_allclose(dec.sum((1,2)),q,atol=1.e-12)
    steps=selected[:,:,0].sum(1)*POP*PANELS
    np.testing.assert_allclose(steps,np.round(steps*2.)/2.,rtol=0.,atol=1.e-7)
    return dict(source=SOURCE,plans=PLANS,ages=AGES,openings=TOTAL,paired_batches=256,
                reps=REPS,seed=SEED,critical=k,base=cv.tolist(),critical_510=k510,band_510=band510.tolist(),
                extra_steps=steps.tolist(),copies=(np.sum(PLANS,1)*PANELS).tolist(),
                extra_by_age=(selected[:,:,0]*POP*PANELS).tolist(),
                cost_pct=p.tolist(),contrast_pct=q.tolist(),band_6=band.tolist(),
                percentile=np.quantile(rb,[.025,.975],axis=0).transpose(1,2,0).tolist(),
                drop_one=np.stack([jk.min(0),jk.max(0)],-1).tolist(),
                by_age_task=dec.tolist())


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])/'expand76formal.json'),indent=1,allow_nan=False))
