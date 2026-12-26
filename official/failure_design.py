"""Fit only on ten-bin data. Evaluate locked proposals on independent full-support slot data."""
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from failure_law import fit,value,AXES,CANDIDATES
from failure_stats import band
from mirror_table_joint import CODE,ACTIVE,FIRST

SEED=8126102
DRAWS=10000
ARMS=('ten',*CANDIDATES,'slot')
LABELS=('starts','time','failure','reference','raw','adam','hit','mass')
NAMES=tuple(key+':'+axis for key in ARMS[1:] for axis in AXES)
SEAL=('base','index','labels','lower','n','mass','task_n','names')
RAW='failureten81formal.json'
VAL='failureslot81formal.json'
FIT='failureFit81.json'


def source(file,pin):
    s=file.read_bytes()
    assert len(pin)==64 and sha256(s).hexdigest()==pin
    return json.loads(s)


def observations(d,k):
    assert k in (1,2)
    tag='ten' if k==1 else 'slot'
    assert d['mode']=='formal' and d['table']==tag and d['version']==CODE[k]
    info=d['grouped']
    assert info['base']==ACTIVE[1] and info['actual']==ACTIVE[k]
    assert tuple(info['names'])==LABELS and sum(info['task_n'])==sum(info['n'])==262144
    assert [r['index'] for r in d['rows']]==list(range(FIRST[k],FIRST[k]+96))
    rows=np.array(info['values'],float)
    assert rows.shape==(96,31,8) and np.isfinite(rows).all()
    a=rows[:,-1]
    b=rows[:,:-1]
    p=np.asarray([r['pool'] for r in d['rows']])
    e=np.asarray([r['counts'] for r in d['rows']])
    np.testing.assert_allclose(a,np.column_stack([p[:,:,:2].sum(1),p[:,1:,3].sum(1),e[:,:,[0,11,12]].sum(1),
                                                 p[:,1:,0].sum(1),p[:,1:,2].sum(1)]),rtol=1.e-10,atol=1.e-7)
    np.testing.assert_allclose(a[:,[0,3,7]],b.sum(1)[:,[0,3,7]],rtol=1.e-10)
    if k==1:
        np.testing.assert_allclose(a,b.sum(1),rtol=1.e-10,atol=1.e-7)
    return rows,{s:info[s] for s in SEAL}


def moments(values,r):
    n=values[:,0].sum()
    m=values[:,3].sum()
    assert n>0 and m>0 and (values[:,1]>0).all()
    a=values[:,1]/(n*r)
    b=values[:,[2,4,5]].T*r/np.array([[n],[m],[m]])
    return a,b


def push(rows,r,s):
    assert abs(s.sum()-1.)<1.e-11 and min(s)>0.
    z=rows[:,:-1].copy()
    h=s/r
    z[:,:,[1,6]]*=h[None,:,None]
    z[:,:,[2,4,5]]/=h[None,:,None]
    return z.sum(1)


def objective(x):
    assert x.shape[-1]==8 and np.isfinite(x).all()
    assert min(x[...,0].min(),x[...,1].min(),x[...,3].min())>0
    return (x[...,1:2]/x[...,0:1])*x[...,[2,4,5]]/x[...,[0,3,3]]


def summarize(v):
    starts,time,q,refs,raw,adam,positive,mass=v
    c=time/starts
    r=positive/starts
    mu=mass/starts
    frac=mass**2/(q*positive)
    ess=1.e4*mass**2/(q*time)
    np.testing.assert_allclose(ess,1.e4*r*frac/c,rtol=1.e-12)
    np.testing.assert_allclose(ess,1.e4*mu*mu/objective(v)[0],rtol=1.e-12)
    return dict(starts=int(starts),refs=int(refs),C=c,r=r,mu=mu,Q=q/starts,mean=mu/r,
                equal_fraction=frac,positive_rate=1.e4*positive/time,ess_per_10k=ess,
                objectives=objective(v).tolist())


def freeze(folder,pin):
    d=source(folder/RAW,pin)
    rows,law=observations(d,1)
    labels=np.asarray(law['labels'])
    task=labels[:,0]
    r,l=map(np.array,(law['mass'],law['lower']))
    a,b=moments(rows[:,:-1].sum(0),r)
    np.testing.assert_allclose(value(a,b,r),objective(rows[:,-1].sum(0)),rtol=1.e-10)
    fit_data=fit(a,b,r,l,task)
    for k,h in fit_data['solutions'].items():
        s=np.asarray(h['mass'])
        h['task_mass']=np.bincount(task,weights=s).tolist()
        h['variation']=.5*np.abs(s-r).sum()
        v=push(rows,r,s).sum(0)
        np.testing.assert_allclose(value(a,b,s),objective(v),rtol=1.e-11)
        h['observed']=summarize(v)
    return dict(source=pin,policy=d['policy'],center=d['center'],layout=law,
                axes=AXES,coefficients=dict(a=a.tolist(),b=b.tolist()),**fit_data)


def contrast(values):
    assert values.shape[-2:]==(4,8)
    v=objective(values)
    assert (v[...,0,:]>0).all()
    return (v[...,1:,:]/v[...,:1,:]-1.).reshape(-1,len(NAMES))


def evaluation(rows,law,sol,draws=DRAWS):
    r=np.asarray(law['mass'])
    l=np.asarray(law['lower'])
    assert abs(r.sum()-1.)<1.e-11 and np.all(r>=l) and np.min(l)>0.
    parts=[push(rows,r,r)]
    a,b=moments(rows[:,:-1].sum(0),r)
    for key in CANDIDATES:
        s=np.asarray(sol[key]['mass'])
        assert (s>=l).all()
        parts.append(push(rows,r,s))
        np.testing.assert_allclose(value(a,b,s),objective(parts[-1].sum(0)),rtol=1.e-11)
    parts.append(rows[:,-1])
    x=np.stack(parts,axis=1)
    np.testing.assert_allclose(x[:,:,7],np.broadcast_to(x[:,0:1,7],x[:,:,7].shape),rtol=1.e-10)
    total=x.sum(0,keepdims=True)
    actual=contrast(total)
    rng=np.random.default_rng(SEED)
    bootstrap=[]
    for i in range(0,draws,128):
        ids=rng.integers(0,len(x),(min(draws-i,128),len(x)))
        bootstrap.append(contrast(x[ids].sum(1)))
    stats=band(NAMES,actual,np.vstack(bootstrap))
    assert stats['family']==9
    joint={k:all(stats['rows'][k+':'+a]['joint'][1]<0. for a in AXES) for k in ARMS[1:]}
    summaries={k:summarize(t) for k,t in zip(ARMS,total[0],strict=True)}
    return dict(arms=summaries,same_direction=joint,intervals=stats,seed=SEED,draws=draws,
                batch_moments=x.tolist())


def review(folder,ten,fit_pin,slot):
    lock=source(folder/FIT,fit_pin)
    assert lock['source']==ten
    assert json.loads(json.dumps(freeze(folder,ten),allow_nan=False))==lock
    data=source(folder/VAL,slot)
    assert data['policy']==lock['policy'] and data['center']==lock['center']
    rows,law=observations(data,2)
    assert law==lock['layout']
    return dict(files={RAW:ten,FIT:fit_pin,VAL:slot},**evaluation(rows,law,lock['solutions']))


if __name__=='__main__':
    assert len(sys.argv) in (3,5)
    fn=freeze if len(sys.argv)==3 else review
    print(json.dumps(fn(Path(sys.argv[1]),*sys.argv[2:]),allow_nan=False,indent=1))
