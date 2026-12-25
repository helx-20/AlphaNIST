"""Hold the conditional fork schedule fixed. Compare carried task proportions on the last 192 blocks."""
from pathlib import Path
import json,sys
import numpy as np
from fork_mixture import fit,lower
from task_credit_stats import source,calc,VERSIONS,TASKS,AXES,digest

SEED=76251241
BOOT=10000
MARGINS='c6e7958ec160841af1ed0d3e5ced9bf14a22ec17decd5e4732415e360497d473'
PARTS={"current":"9c8e30e6c7acb0f5a130bb950eb2b97cf36c4420e6e79cba404b38ba54110a97","ten":"abede73d683281404ac43c45c62b16391d975879c98e0cec0b981d2a3dd4846a","slot":"49771d8f53c306a1f6512bbc672ed5eb26e1ae819a6082b757835b7c1342b1c5"}
KEYS=('base','duration','factor','both','plain')
PAIRS=(('d','f'),('r','f'),('b','f'),('u','n'),('b','p'),('b','u'))


def totals(y):
    assert y.ndim==3 and y.shape[1:]==(5,21) and np.isfinite(y).all()
    n=y[:,:,0].sum(1)
    m=y[:,:,4].sum(1)
    assert (n>0).all() and (m>0).all()
    c=y[:,:,1]/n[:,None]
    v=y[:,:,2:4]/n[:,None,None]
    d=y[:,:,18]/m[:,None]
    g=y[:,:,19:21]/m[:,None,None]
    copies=y[:,:,17]/m[:,None]
    assert (v>0).all() and (c>0).all() and (v-g>0).all() and (d>=copies).all() and (copies>=0).all()
    return c,v,d,g,copies


def freeze(y,info):
    assert y.shape==(96,5,21)
    x=y.sum(0,keepdims=True)
    c,v,d,g,_=(k[0] for k in totals(x))
    m=np.array(info['mass'])
    f=.5/np.array(info['minimum'])
    rules=fit(c,v[:,0],d,g[:,0],m,f)
    assert tuple(rules)==KEYS
    bound={}
    for key,t,b in [('plain',c,v[:,0]),('both',c+d,(v-g)[:,0])]:
        reference=t.sum()*b.sum()
        r=np.sqrt(b/t)
        r=r/(r@m)
        a=rules[key]
        bound[key]=dict(open=lower(t,b)/reference-1.,feasible=bool((r>=f).all()),
                        limit=(a@t)*(b@(1./a))/reference-1.,unrestricted=r.tolist())
    return dict(m=m.tolist(),floor=f.tolist(),bound=bound,
                a={k:v.tolist() for k,v in rules.items()})


def estimate(y,table):
    c,v,d,g,r=totals(y)
    a={k:np.array(z) for k,z in table['a'].items()}
    m,f=(np.asarray(table[k]) for k in ('m','floor'))
    assert tuple(a)==KEYS and (f>0).all()
    for z in a.values():
        assert np.isfinite(z).all() and (z>=f).all() and abs(m@z-1.)<1.e-10
    base=c.sum(1)[:,None]*v.sum(1)
    result={}
    diag={}
    for key,rule,split in [('n','base',False),('u','plain',False),('f','base',True),
                           ('d','duration',True),('r','factor',True),('b','both',True),('p','plain',True)]:
        x=a[rule]
        steps=(c+d if split else c)*x
        cost=steps.sum(1)
        b=(v-g if split else v)/x[None,:,None]
        z=cost[:,None,None]*b/base[:,None,:]
        result[key]=z.sum(1)
        assert (cost>0).all() and np.isfinite(z).all()
        direct=(steps.sum(1)[:,None]*b.sum(1))/base
        np.testing.assert_allclose(result[key],direct,rtol=5.e-13,atol=1.e-13)
        diag[key]=dict(mode=rule,split=split,mass=(m*x).tolist(),
                       min_nq=float(np.min(.5*x/f)),
                       clipped=np.where(np.abs(x-f)<1.e-11)[0].tolist(),
                       steps=steps[0].tolist(),cost=float(cost[0]),weight=(steps[0]/cost[0]).tolist(),
                       copies=float(10000.*(r[0]@x)/cost[0]) if split else 0.,
                       all_change=(result[key][0]-1.).tolist(),rj=(z[0,4]-v[0,4]/v[0].sum(0)).tolist())
    np.testing.assert_allclose(result['n'],1.,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(result['f']-1.,calc(y)[0][:,-1].sum(1),rtol=1.e-10,atol=1.e-12)
    delta=np.stack([result[h]-result[k] for h,k in PAIRS],axis=1)
    np.testing.assert_allclose(delta[:,5],(result['f']-1.)+delta[:,2]-delta[:,3],rtol=0.,atol=1.e-12)
    return delta,diag


def sample(y,seed):
    assert y.shape==(192,5,21)
    z=np.zeros((BOOT,105))
    for v in np.split(y.reshape(192,105),2):
        z+=seed.multinomial(96,np.full(96,1/96.),size=BOOT)@v
    return np.concatenate((y.sum(0,keepdims=True),z.reshape(-1,5,21)))


def intervals(x):
    assert x.shape==(10001,3,6,2) and np.isfinite(x).all()
    sd=x[1:].std(axis=0,ddof=1)
    usable=sd>1.e-14
    assert usable.any()
    peak=np.max(np.abs((x[1:,usable]-x[0,usable])/sd[usable]),1)
    k=float(np.quantile(peak,.95))
    assert 0<k<np.inf
    return sd,usable,k


def run(folder):
    fp=folder/'shareMargins76.json'
    assert digest(fp)==MARGINS
    margin=json.loads(fp.read_bytes())
    assert tuple(margin)==tuple(VERSIONS)
    data={}
    meta={}
    for name,(_,_,_,_,law) in VERSIONS.items():
        x,inp=source(folder,name)
        assert inp['sha']==PARTS[name] and margin[name]['law']==law
        assert margin[name]['counts']==[51798,50026,52096,54388,53836]
        meta[name]=dict(source=inp,train=freeze(x[:96],margin[name]))
        data[name]=x[96:]
    draws=[]
    gen=np.random.default_rng(SEED)
    for name,y in data.items():
        value,notes=estimate(sample(y,gen),meta[name]['train'])
        meta[name].update(diagnostics=notes,nref=int(y[:,:,0].sum()),births=int(y[:,:,4].sum()))
        draws.append(value)
    x=np.stack(draws,1)
    sd,flag,k=intervals(x)
    for i,name in enumerate(data):
        rows={}
        for j,(left,right) in enumerate(PAIRS):
            row={}
            for h,axis in enumerate(AXES):
                v=float(x[0,i,j,h])
                e=float(sd[i,j,h])
                row[axis]=dict(value=v,se=e,joint=[v-k*e,v+k*e] if flag[i,j,h] else None)
            rows[left+'-'+right]=row
        meta[name]['rows']=rows
    assert digest(fp)==MARGINS
    return dict(tags=list(TASKS),margins=MARGINS,draws=BOOT,seed=SEED,family=int(flag.size),
                valid=int(flag.sum()),critical=k,arms=meta)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
