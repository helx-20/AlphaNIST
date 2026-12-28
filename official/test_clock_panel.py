import copy
import numpy as np
import dense_source as src
import return_source as recovery
import clock_source as clk
from clock_panel import label,BASE,confirm,ARMS,AGES
from clock_compare import PAIRS, analyze,draw_by_task,SEED
from five_banks import BANKS


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError('expected rejection')


def check(a):
    actor='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    train={BASE:dict(sha=actor,age=84000,entropy_off=0,entropy_on=4000)}
    for m in src.ARMS:
        k=label(m,a)
        assert src.parse(k)==(84,m,a)
        assert [src.device(k,b) for b in BANKS]==[0,0,1,0,1]
        train[k]=dict(sha=k,pilot=m,age=a*1000,entropy_on=1000*(a-84),entropy_off=0,
                      copies=src.bags.BAGS.get(m),dataset=m,code=src.TRAIN if m=='plain' else src.REV,
                      parent=actor,receipt='sha',initial='init'+m,first=[['card0',m+'c'],['card1',m+'d']])
    for m,f in recovery.bags.ARMS.items():
        k=label(m,a)
        assert recovery.parse(k)==(84,m,a)
        assert [recovery.device(k,b) for b in BANKS]==[0,0,1,0,1]
        train[k]=dict(train[label(f,a)],recovery=True,dataset=m,code=recovery.REV,sha=k,pilot=m)
    for m,flag in clk.bags.ARMS.items():
        k=label(m,a)
        assert clk.parse(k)==(84,m,a)
        assert [clk.device(k,b) for b in BANKS]==[0,0,1,0,1]
        train[k]=dict(train[label('backdeep',a)],adaptive=flag,dataset=m,code=clk.REV,sha=k,pilot=m)
    confirm(a,train)
    for k,d in train.items():
        for field in d:
            b=copy.deepcopy(train)
            b[k][field]=[['card9','f'],['card1','g']] if field=='first' else (
                         train[BASE]['sha'] if field=='sha' and k!=BASE else
                         train[label('plain',a)]['pilot'] if field=='pilot' and k!=label('plain',a) else
                         train[label('deepbag',a)]['pilot'] if field=='pilot' else 'bad')
            reject(lambda:confirm(a,b))


def test():
    for a in AGES:
        check(a)
    for bad in ['w88plain84','w89plain85','u88plain85','w88deepbag89','w88plain085','w88tree85']:
        reject(lambda:src.parse(bad))
    rng=np.random.default_rng(30003)
    y=rng.integers(0,3,size=(5,5,8,24))
    slots=np.broadcast_to([0,1,0,2,3,3,0,6],y.shape[:-1])
    reject(lambda:analyze(y,slots,200))
    y[...,20:]=y[...,20:21]
    draws=draw_by_task(y==0,slots,200)
    raw=np.zeros_like(draws)
    gen=np.random.default_rng(SEED)
    for l in range(5):
        for t in range(5):
            ids=slots[l,t]
            unique=np.unique(ids)
            perm=gen.choice(unique,(200,len(unique)))
            for j,row in enumerate(perm):
                ix=np.concatenate([np.where(ids==s)[0] for s in row])
                raw[t,j]+=20*(y[l,t,ix]==0).mean(0)
    np.testing.assert_allclose(draws,raw,atol=1.e-10)
    stats=analyze(y,slots,200)
    assert stats['family']==45 and stats['slots']==125
    for a,b in PAIRS:
        d=stats['items']
        np.testing.assert_allclose(d[a+'_'+b+'_mean']['pp'],np.mean([d[f'{a}_{b}_{j}']['pp'] for j in AGES]))
    y[:,:,:,3]=0
    assert analyze(y,slots,200)['end_failure_ratio']['F_P'] is None
    print('CLOCK_PANEL_OK')


if __name__=='__main__':
    test()
