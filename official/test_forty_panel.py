"""Negative receipt tests and paired slot bootstrap checks, CPU only."""
from copy import deepcopy
import numpy as np
from forty_panel import label, joint, AGES, ARMS, SCALE, SEED
from forty_scale import small,big
LAUNCH={**small.LAUNCH,**big.LAUNCH}
from forty_scale import certify, ORIGINAL, CELLS
from ranked_scale import CATALOG, FULL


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
        assert k==label(v,a)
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
    rng=np.random.default_rng(13247)
    slots=rng.integers(0,6,(5,5,22))
    base=rng.integers(0,2,(*slots.shape,3),np.int8)
    z={(v,a):np.concatenate([base,rng.integers(0,2,base.shape,np.int8)],axis=-1)
           for v in ARMS for a in AGES}
    d=joint(z,slots,100)
    cut={k:v for k,v in z.items() if k[0] not in ('gqna','gqza')}
    six=joint(cut,slots,100,True)
    assert six['family']==len(six['items'])==54
    for k,x in six['items'].items():
        assert not k.startswith('gq') and abs(d['items'][k]['pp']-x['pp'])<1.e-10
    active={k:v for k,v in cut.items() if k[0] not in ('gsza','gdza')}
    four=joint(active,slots,100,'four')
    assert four['family']==len(four['items'])==36
    assert set(four['items'])<set(six['items'])
    for k,x in four['items'].items():
        assert abs(d['items'][k]['pp']-x['pp'])<1.e-10
    deny(joint,cut,slots,100,'four')
    deny(joint,active,slots,100,True)
    deny(joint,z,slots,100,True)
    deny(joint,cut,slots,100)
    assert d['family']==len(d['items'])==72
    # Form all effects from the sampled binary outcomes, never split interactions.
    U={}
    def rate(v,a):
        n,h,f,x,y,t=np.moveaxis(z[v,a].astype(float),-1,0)
        k=f'{v}_{a}_'
        U[k+'origin']=t-f
        U[k+'half']=t-y
        U[k+'half_change']=(t-f)-(y-h)
        U[k+'raw_change']=(t-f)-(x-n)
    for v in ARMS:
        for a in AGES:rate(v,a)
        U[v+'_tail']=U[v+'_120_origin']-U[v+'_115_origin']
    assert list(U)==d['order']
    data=np.stack(list(U.values()),-1)
    assert data.max()==2 and data.min()==-2
    mark=np.zeros((100,72))
    gen=np.random.default_rng(SEED)
    for j in range(5):
        for i in range(5):
            k=slots[j,i]
            ids=np.unique(k)
            for t in range(100):
                picked=gen.choice(ids,len(ids))
                lanes=np.concatenate([np.where(k==s)[0] for s in picked])
                mark[t]+=4.*data[j,i,lanes].mean(0)
    mean=100*data.mean((0,1,2))
    se=mark.std(0,ddof=1)
    crit=np.quantile((np.abs(mark-mean)/se).max(axis=1),.95)
    np.testing.assert_allclose(d['critical'],crit,rtol=1.e-12)
    for ix,row in enumerate(d['items'].values()):
        np.testing.assert_allclose(row['joint'],mean[ix]+np.array([-1,1])*crit*se[ix],atol=1.e-11)
    key=next(iter(z))
    q=z[key].copy()
    q[1,2,1,0]^=1
    deny(joint,{**z,key:q},slots,100)
    q=z[key].copy()
    q[1,2,1,5]=-1
    deny(joint,{**z,key:q},slots,100)
    deny(joint,{k:v for k,v in z.items() if k!=key},slots,100)
    print('16 inputs, 72, 54 and 36 contrasts and paired resampling verified',crit)


if __name__=='__main__':
    test_inputs()
    test_intervals()
