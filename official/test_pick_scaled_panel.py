from pathlib import Path
import json
import numpy as np
import pick_scaled_panel as base
from pick_scaled_compare import analyze,contrast,draw_by_task,SEED
from test_pick_scaled import reject


def audit():
    count=0
    for stage in ('W86','A86','R86','P86','P88','A88','P90','A90'):
        old=base.OLD.get(stage,base.new)
        k=base.new.key(stage)
        m=json.loads((base.HERE/old.metadata(k)).read_bytes())
        t=m['train']
        r=base.confirm(stage,m,t)
        for name,v in [('source','0'*64),('name','x'),('gpu',[0]*5),('multiplier',.51)]:
            reject(base.confirm,stage,dict(m,models={k:{**r,name:v}}),t)
            count+=1
        for name,v in [('age',85100),('dataset','other'),('entropy_on',1999),('entropy_off',1)]:
            z={**t,name:v}
            reject(base.confirm,stage,dict(m,train=z),z)
            count+=1
        reject(base.confirm,stage,dict(m,seeds=m['seeds'][::-1]),t)
        count+=1
    return count


def boot():
    rng=np.random.default_rng(170)
    y=rng.integers(3,size=(5,5,13,12))
    s=rng.integers(4,size=y.shape[:-1])
    full=analyze(y,s,200)
    assert full['family']==12 and full['seed']==118906
    actual=draw_by_task(y==0,s,200)
    # Use literal duplicated rows instead of counts per slot.
    r=np.random.default_rng(SEED)
    alt=np.zeros_like(actual)
    for i in range(5):
        for j in range(5):
            z=np.unique(s[i,j])
            h=r.integers(0,len(z),size=(200,len(z)))
            ids=[np.flatnonzero(s[i,j]==k) for k in z]
            for b,p in enumerate(h):
                alt[j,b]+=(y[i,j,np.concatenate([ids[k] for k in p])]==0).mean(0)*20
    np.testing.assert_allclose(alt,actual,atol=1e-11)
    u=alt.mean(0).reshape(200,3,4)
    w=(y==0).mean(axis=(0,1,2)).reshape(3,4)*100
    pairs={f'W_{c}_{a}':((j,0),(j,i+1)) for j,a in enumerate((86,88,90)) for i,c in enumerate('RPA')}
    pairs.update(W_88_86=((1,0),(0,0)),W_90_88=((2,0),(1,0)),W_90_86=((2,0),(0,0)))
    z=[]
    for name,(a,b) in pairs.items():
        delta=u[(slice(None),*a)]-u[(slice(None),*b)]
        point=w[a]-w[b]
        e=delta.std(ddof=1)
        t=full['items'][name]
        np.testing.assert_allclose([point,e],[t['pp'],t['se']],atol=1e-11)
        z.append(abs(delta-point)/e)
    q=np.quantile(np.max(z,axis=0),.95)
    np.testing.assert_allclose(q,full['critical'],atol=1e-11)
    y[...,:]=y[...,0:1]
    x=analyze(y,s,100)
    assert len(x['zero'])==12 and x['critical'] is None
    y[...,2]=5
    reject(analyze,y,s,100)
    reject(contrast,np.ones(11))
    print('matched 200 direct draws, 12 paired differences, all-zero family and',audit(),'invalid records')


if __name__=='__main__':
    boot()
