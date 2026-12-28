"""Check data lineage, three-digit names, paired resampling and 18 pre-registered contrasts."""
from hashlib import sha256
import json
import numpy as np
from hundred_source import parse,key,release,AGES,ARMS,HERE,BANK,device
from hundred_panel import origin,at,CODES
from hundred_stats import analyze,contrast,draw_by_task,ORDER,SEED
from five_banks import BANKS
from test_long_build import entry
from long_build import original
from long_parent import phase


def reject(f,*args):
    try:
        f(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('wrong input accepted')


def names():
    names=set()
    for m in ARMS:
        up=original(m)[0]['reach.json']
        for k in (92,96):
            data=entry(m,k,up)
            for a in AGES:
                if not k<a<=k+4:
                    reject(key,k,m,a)
                    continue
                name=key(k,m,a)
                assert parse(name)==(k,m,a) and name not in names
                assert [device(name,s) for s in BANKS]==[0,0,1,0,1]
                names.add(name)
                j=(a-k)*1000
                cfg=phase(k)
                demo=dict(stem=ARMS[m]+f"GrowplainS{cfg['first']}U4000",code='3'*40,bank=BANK,
                          method='growplain',age=a*1000,arm='control',parent=data['actor'],ticks=j*32,
                          solver_faults=0,entropy_off=0,entropy_on=j,changes=[dict(at=t) for t in (64000,128000) if t<=j*32],
                          first=[],initial=[],pilot='0'*64,model=dict(sha='a'*64),training=[],log='2'*64,lr=1.e-5)
                assert release(k,m,a,data,demo,demo['code'])['recovery']==(m=='stayback')
                for f in ('method','code','stem','age','arm','parent','ticks','solver_faults','entropy_off','entropy_on'):
                    reject(release,k,m,a,data,dict(demo,**{f:'bad'}),demo['code'])
                reject(release,k,m,a,data,dict(demo,changes=[dict(at=32000)]),demo['code'])
            up=json.dumps(data).encode()
    assert len(names)==15
    for s in ('h100plain00','h100plain96','h100lateback100','h96stayfresh95','h96stayback100','h100plain0100'):
        reject(parse,s)
    assert [origin(a) for a in (85,88,89,92,96,97,100)]==[84,84,88,88,92,96,96]
    assert all(at(a,m)[0] in names for a in AGES for m in CODES)


def stats():
    # Unequal slot frequencies, a constant contrast and a 96k outlier.
    g=np.random.default_rng(43)
    y=g.integers(0,3,size=(5,5,9,40))
    slots=np.tile([0,1,1,1,2,2,3,4,4],(5,5,1))
    x=g.normal(size=(23,40))
    z=contrast(x)
    for c in CODES:
        x[:,ORDER.index((c,96))]=1.e6
    assert len(z)==18
    base=contrast(x)
    for h in base:
        np.testing.assert_array_equal(base[h],z[h])
    def avg(c,first):
        return np.mean([x[:,ORDER.index((c,j))] for j in range(first,first+4)],axis=0)
    np.testing.assert_allclose(z['MR_M_late_minus_mid'],avg('MR',97)-avg('M',97)-avg('MR',89)+avg('M',89))
    np.testing.assert_allclose(z['P_start'],avg('P',97)-x[:,0])
    y[...,-1]=y[...,-2]
    rng=np.random.default_rng(SEED)
    brute=np.zeros((5,200,40))
    for b in range(5):
        for t in range(5):
            for j in range(0,200,100):
                samples=rng.integers(0,5,size=(100,5))
                for r,ids in enumerate(samples):
                    lanes=np.concatenate([np.flatnonzero(slots[b,t]==k) for k in ids])
                    brute[t,j+r]+=(y[b,t,lanes]==0).mean(0)*20
    actual=draw_by_task(y==0,slots,200)
    np.testing.assert_allclose(actual,brute,atol=1.e-11,rtol=1.e-12)
    result=analyze(y,slots,200)
    assert result['family']==18 and result['slots']==125
    for h,v in contrast(brute.mean(0)).items():
        np.testing.assert_allclose(result['items'][h]['se'],v.std(ddof=1))
    for c in CODES:
        for a in range(97,101):
            y[...,ORDER.index((c,a))]=0
    assert analyze(y,slots,200)['items']['MR_P_late']['direction']=='undefined'


if __name__=='__main__':
    names()
    stats()
    print('All 15 endpoint names, negative tests, 18 contrasts and unequal slot checks passed')
