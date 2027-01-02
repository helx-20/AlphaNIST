"""Negative receipt tests and paired slot bootstrap checks, CPU only."""
from copy import deepcopy
import numpy as np
from ranked_panel import label, contrast, AGES, ARMS, SCALE, PAIRING, ALL
from ranked_scale import certify, ORIGINAL, CATALOG, FULL, CELLS, LAUNCH


def deny(f,*args):
    try: f(*args)
    except (KeyError,ValueError,AssertionError): return
    raise AssertionError('accepted invalid input')


def fake(v,a):
    ranks,method,code,reader=ARMS[v]
    u=(a-113)*1000
    stream={x:'1'*64 for x in ['initial_rng','actions','before_update','rng','lr_sha','table','weight']}
    stream.update(last_lr=1.e-5,min_lr=1.e-5,max_lr=2.e-5,first=['2'*64]*3)
    ck=dict(iteration=a*1000,sha='3'*64,adam=2260020+20*u,lr=1.e-5,tail=350 if a==120 else 352)
    return dict(bank=CATALOG,checkpoint=ck,code=code,leg=7000,method=method,parent=ORIGINAL,
                run=f'Clean{method.capitalize()}{v}GrowplainS96U7000',score='-',screen=FULL,sha_launch=LAUNCH[v],
                steps=ranks*131072*u,streams={str(i):deepcopy(stream) for i in range(96,96+ranks)},
                updates=u,reader=reader)


def test_inputs():
    for k,(v,p,a) in CELLS.items():
        assert k==label(v,p,a)
        r=fake(v,a)
        certify(k,r)
        for key in r: deny(certify,k,{**r,key:'0'*64} if key not in ('streams','checkpoint') else {**r,key:{}})
        for field,value in [('tail',353),('iteration',a*1000+1),('adam',2260020),('sha','3'*63),('lr',0.)]:
            deny(certify,k,dict(r,checkpoint=dict(r['checkpoint'],**{field:value})))
        bad=deepcopy(r)
        bad['streams']['96']['weight']=''
        deny(certify,k,bad)
        for alt in CELLS:
            if CELLS[alt][::2]!=(v,a): deny(certify,alt,r)


def test_intervals():
    rng=np.random.default_rng(1432)
    keys=rng.integers(0,300,(5,5,4096))
    start=rng.integers(0,4,(*keys.shape,2),np.int8)
    x={(a,v):np.concatenate([start,rng.integers(0,4,start.shape,np.int8)],axis=-1)
       for a in AGES for v in ALL}
    for i,p in enumerate(SCALE):
        r=contrast(x,keys,p,100)
        cut={k:v for k,v in x.items() if k[1] not in ('gqna','gqza')}
        subset=contrast(cut,keys,p,100,True)
        assert subset['family']==len(subset['items'])==18
        for key,item in subset['items'].items():
            assert 'gq' not in key
            assert abs(item['pp']-r['items'][key]['pp'])<1.e-10
            assert subset['detail'][key]==r['detail'][key]
        deny(contrast,x,keys,p,100,True)
        deny(contrast,cut,keys,p,100)
        assert r['family']==39 and len(r['order'])==39 and len(set(r['order']))==39
        assert r['critical']>1
        for a in AGES:
            for left,right in PAIRING:
                k=f'{a}_{left}_{right}'
                j=np.count_nonzero(x[a,left][...,i+2]==0)
                m=np.count_nonzero((start[...,i] if right=='origin' else x[a,right][...,i+2])==0)
                assert abs(r['items'][k]['pp']*1024-(j-m))<1.e-9
                assert r['detail'][k]['change'][0]==j-m
                assert sum(r['detail'][k]['by_bank'])==j-m
        bad=deepcopy(x)
        bad[115,'bn'][0,0,0,i]^=1
        deny(contrast,bad,keys,p,100)
        bad.pop((115,'bn'))
        deny(contrast,bad,keys,p,100)


if __name__=='__main__':
    test_inputs()
    test_intervals()
    print('PASSED 24 labels, receipt mismatches, 2 paired families of 39 and 18, altered parent and missing run')
