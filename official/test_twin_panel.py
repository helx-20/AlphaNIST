"""Exercise all evaluation gates, the 45 slots of the decision table and clustered denominators."""
from copy import deepcopy
import json
import numpy as np
from twin_compare import (analyze,contrast,effects,draw_by_task,SEED,AGES,CODES,NAMES)
from twin_panel import (ARMS,BASE,M,MR,label,confirm,trial)


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,ValueError,KeyError):
        return
    raise AssertionError(fn)


def identities():
    root=trial.HERE
    assert trial.bags.gate(root)==__import__('twin_panel').PRIOR
    for a in AGES:
        parents=json.loads((root/'returnPoint88.json').read_bytes())['training']
        data={k:parents[k] for k in (BASE,M,MR)}
        data[label('plain',a)]=dict(sha='ref',pilot='control')
        for tag,(name,on) in trial.bags.ARMS.items():
            k=label(tag,a)
            assert trial.parse(k)==(88,tag,a)
            assert [trial.device(k,i) for i in (8741,2454000,2454100,2454200,2454300)]==[0,0,1,0,1]
            _,_,parent,h=trial.resolve(88,tag)
            steps=(a-88)*1000
            f=dict(stem=tag.capitalize()+'GrowplainS82U4000',code=trial.REV,bank=trial.BANK,
                   age=a*1000,parent=parent['actor'],method='growplain',ticks=steps*32,arm='control',
                   solver_faults=0,entropy_on=steps,entropy_off=0,first='pair'+name,initial='pair'+name,
                   model=dict(sha=tag),training={},log=k,lr=1.e-4,pilot=tag,
                   changes=[dict(at=i) for i in (64000,128000) if i<=steps*32])
            z=trial.release(88,tag,a,parent,f)
            data[k]=dict(**z,receipt=h,initial_table=parent['table'],initial_risk=parent['risk'],
                         initial_lr=parent['lr'],copies=trial.BAGS['mildbag'],dataset=tag,
                         code=trial.REV,origin=name,recovery=on)
            for col in ('bank','code','arm','stem','method','parent','solver_faults','entropy_on','age',
                        'entropy_off','ticks','changes'):
                reject(trial.release,88,tag,a,parent,{**f,col:1 if col!='changes' else [dict(at=-1)]})
        confirm(a,data)
        for tag in ARMS[1:]:
            for col in ('initial_lr','initial_risk','initial_table','first','initial','origin','recovery',
                        'copies','receipt','code','dataset','parent','entropy_on','age','entropy_off'):
                mod=deepcopy(data)
                mod[label(tag,a)][col]=None
                reject(confirm,a,mod)
    for k in ('w92stayfresh88','w92stayfresh93','w92stayfresh900','w92unknown89','w88stayback89'):
        reject(trial.parse,k)


def statistics():
    p=np.array([1,4,8,12,26])
    assert list(effects(p).values())==[8,18,4,14,10,3,7,11,25]
    rng=np.random.default_rng(731)
    slots=rng.integers(0,7,(5,5,23))
    y=rng.integers(0,3,(*slots.shape,20))
    results=analyze(y,slots,100)
    assert results['family']==45 and results['trials']==slots.size
    direct={}
    for j,a in enumerate(AGES):
        u=(y[...,j::4]==0).mean((0,1,2))*100
        direct.update({f'{k}_{a}':v for k,v in effects(u).items()})
    for k in NAMES:
        direct[k+'_mean']=np.mean([direct[f'{k}_{a}'] for a in AGES])
    for k,v in direct.items():
        np.testing.assert_allclose(results['items'][k]['pp'],v,atol=1e-12)
    # Materialize full clusters and recompute denominators with deliberately uneven multiplicity.
    rnd=np.random.default_rng(SEED)
    check=np.zeros((5,100,20))
    for bank,sl in enumerate(slots):
        for task,row in enumerate(sl):
            groups=[np.where(row==s)[0] for s in np.unique(row)]
            for i,draw in enumerate(rnd.integers(0,len(groups),(100,len(groups)))):
                j=np.concatenate([groups[k] for k in draw])
                check[task,i]+=(y[bank,task,j]==0).mean(0)*20.
    np.testing.assert_allclose(check,draw_by_task(y==0,slots,100),atol=1e-12)
    for k,v in contrast(check.mean(0)).items():
        np.testing.assert_allclose(results['items'][k]['se'],v.std(ddof=1),atol=1e-12)
    reject(analyze,y[...,:19],slots,100)
    reject(analyze,y+3,slots,100)


if __name__=='__main__':
    identities()
    statistics()
    print('TWIN_CHECK 16 models, 400 release/panel mutations, 45 contrasts, 25 strata')
