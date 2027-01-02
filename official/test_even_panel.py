"""Negative receipt tests and paired slot bootstrap checks, CPU only."""
from copy import deepcopy
import numpy as np
from even_panel import label, joint, AGES, ARMS, SCALE, PAIRS
from even_scale import certify, ORIGINAL, CATALOG, FULL, CELLS, LAUNCH


def deny(f,*args):
    try: f(*args)
    except (KeyError,ValueError,AssertionError): return
    raise AssertionError('accepted invalid input')


def fake(v,a):
    ranks,method,code,reader=ARMS[v]
    u=(a-113)*1000
    stream={x:'1'*64 for x in ['initial_rng','actions','before_update','rng','lr_sha','table','weight']}
    stream.update(last_lr=1.e-5,min_lr=1.e-5,max_lr=2.e-5,first=['2'*64]*3)
    ck=dict(iteration=a*1000,sha='3'*64,adam=2260020+20*u,lr=1.e-5,tail=350 if a==115 else 352)
    return dict(bank=CATALOG,checkpoint=ck,code=code,leg=2000,method=method,parent=ORIGINAL,
                run=f'Clean{method.capitalize()}{v}GrowplainS96U2000',score='-',screen=FULL,sha_launch=LAUNCH[v],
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
    rng=np.random.default_rng(970275)
    keys=rng.integers(0,300,(5,5,4096))
    x={v:rng.integers(0,4,(*keys.shape,3),np.int8) for v in ('gdna','gqna','gqea','origin','bn')}
    r=joint(x,keys,100)
    assert r['family']==len(r['order'])==len(set(r['order']))==15 and r['critical']>1
    for i,p in enumerate(SCALE):
        for left,right in PAIRS:
            name=f'{left}_{right}_{p}'
            a=x[left][...,i]
            b=x[right][...,i]
            d=(a==0).astype(int)-(b==0)
            assert abs(r['items'][name]['pp']*1024-d.sum())<1.e-9
            assert r['detail'][name]['change']==[int((a==k).sum()-(b==k).sum()) for k in range(4)]
            assert r['detail'][name]['by_bank']==d.sum((1,2)).tolist()
            assert r['detail'][name]['saved']==int((d==1).sum())
            assert r['detail'][name]['lost']==int((d==-1).sum())
    bad=deepcopy(x)
    bad['gqea'][0,0,0,0]=4
    deny(joint,bad,keys,100)
    bad.pop('gqea')
    deny(joint,bad,keys,100)
    r=fake('gqea',115)
    for t in (351,352):
        deny(certify,'evengqean115',dict(r,checkpoint=dict(r['checkpoint'],tail=t)))
    for k in ('evengqean117','evengqnah115','evengqeax115'):
        deny(certify,k,r)


if __name__=='__main__':
    test_inputs()
    test_intervals()
    print('Four-pool even layout: 3 scales, receipt and 15 paired comparison tests passed')
