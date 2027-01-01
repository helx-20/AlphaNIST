"""Exploratory contrasts of magnitude and direction on the registered 24 paired pools."""
import argparse
import json
from pathlib import Path
import numpy as np
from clean_change_gram import SOURCES,METHODS,inputs,check,digest

NAME='cleanChangeGram130.json'
SUM='c47c7af71102bb43622dd3c4c66c1f4ea0d8aca70025dd18a2a81634e8639854'
METRICS=('rates','length','per_lr_total','per_lr_order','per_lr_between',
         'angular_total','angular_order','angular_between','second','raw_between')
SEED=130204
N=24
REPS=10000

def components(g):
    """Unbiased total, within-pool and between-pool variances with two randomizations per pool."""
    g=np.asarray(g,dtype=np.float64)
    methods,k,j=g.shape
    n=k//2
    assert n>=2 and k==j==2*n and np.isfinite(g).all()
    blocks=g.reshape(methods,n,2,n,2)
    second=np.diagonal(g,axis1=1,axis2=2).mean(1)
    dots=blocks.mean((2,4))
    mean_sq=(dots.sum((1,2))-np.trace(dots,axis1=1,axis2=2))/(n*(n-1))
    total=second-mean_sq
    order=second-np.trace(blocks[:,:,0,:,1],axis1=1,axis2=2)/n
    between=total-order
    return np.stack((total,order,between,second,mean_sq),axis=1)


def derive(g,lr):
    length=np.sqrt(np.diagonal(g,axis1=1,axis2=2))
    assert lr.shape==length.shape and (lr>0).all() and (length>0).all()
    raw=components(g)
    per_lr=components(g/lr[:,:,None]/lr[:,None,:])
    angular=components(g/length[:,:,None]/length[:,None,:])
    radial=components(length[:,:,None]*length[:,None,:])
    assert np.allclose(angular[:,3],1)
    return dict(raw=raw,per_lr=per_lr,angular=angular,radial=radial,
                rates=lr.mean(1),length=length.mean(1))


def values(d):
    return np.column_stack([d['rates'],d['length'],d['per_lr'][:,:3],d['angular'][:,:3],d['raw'][:,3],d['raw'][:,2]])


def compare(d):
    v=values(d)
    assert v.shape==(8,len(METRICS)) and (v[[0,7]]>0).all()
    return v[7]/v[0]


def read(p):
    assert digest(p/NAME)==SUM
    state=json.loads((p/NAME).read_bytes())
    assert state['sources']==SOURCES and state['methods']==METHODS
    fields={}
    for arm in SOURCES:
        src=inputs(p,arm)
        for start in [64,0]:
            key=arm+str(start)
            g=np.asarray(state['change'][key])
            w=src['windows'][str(start)]
            check(g,w)
            rate=np.asarray(w['rates'])
            assert rate.shape==(N,2,8,20) and (rate>0).all()
            lr=rate.mean(-1).transpose(2,0,1).reshape(8,2*N)
            assert np.isfinite(lr).all()
            fields[key]=g,lr
    return fields


def summary(fields):
    des={}
    rng=np.random.default_rng(SEED)
    result={}
    widths=[]
    for arm in SOURCES:
        for start in [0,64]:
            key=arm+str(start)
            g,lr=fields[key]
            data=derive(g,lr)
            des[key]={k:v.tolist() for k,v in data.items()}
            if start==0:
                continue
            z=compare(data)
            loo=[]
            for i in range(N):
                keep=np.arange(2*N)//2!=i
                loo.append(compare(derive(g[:,keep,:][:,:,keep],lr[:,keep])))
            influence=(np.mean(loo,axis=0)-np.array(loo))*np.sqrt((N-1)/N)
            se=np.linalg.norm(influence,axis=0)
            assert (se>0).all()
            signs=rng.choice([-1,1],size=(REPS,N))
            widths.append(np.max(np.abs(signs@(influence/se)),axis=1))
            result[arm]={m:dict(ratio=float(x),se=float(s)) for m,x,s in zip(METRICS,z,se,strict=True)}
    critical=float(np.quantile(np.maximum.reduce(widths),.95,method='higher'))
    for rows in result.values():
        for v in rows.values():
            v['interval']=[v['ratio']+side*critical*v['se'] for side in (-1,1)]
    return dict(sources=SOURCES,gram=SUM,methods=METHODS,n=N,columns=['total','order','between','second','mean_sq'],
                seed=SEED,reps=REPS,critical=critical,descriptive=des,results=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    o=parser.parse_args()
    d=summary(read(Path(__file__).resolve().parent))
    with o.output.open('x') as f:
        json.dump(d,f,sort_keys=True,allow_nan=False,indent=2)
