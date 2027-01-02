"""Slow enumeration on a toy population with uneven repeat counts and task sizes after resampling."""
import tempfile
from pathlib import Path
import numpy as np
from onset_bundle import make,check
from onset_stats import ARMS,METHODS,STEPS,MODES,contrasts,analyze,resample


def rejected(fn):
    try:
        fn()
    except (AssertionError,ValueError):
        return
    raise AssertionError('accepted bad input')


def test_all():
    with tempfile.TemporaryDirectory() as root:
        d=Path(root)/'bundle'
        make(Path(__file__).resolve().parent,d)
        check(d)
        with (d/'bridge_rules.py').open('ab') as f:
            f.write(b'# altered')
        rejected(lambda:check(d))
    keys=np.array([[i*10+np.array([1,1,2,3,3,3]) for i in range(5)] for _ in range(2)])
    rng=np.random.default_rng(457)
    values=rng.integers(2,size=keys.shape+(4,))
    actual,counts=resample(keys,values,100,34)
    assert counts==[3]*10
    rng=np.random.default_rng(34)
    slow=[[] for i in range(100)]
    for bank,v in zip(keys,values,strict=True):
        for k,y in zip(bank,v,strict=True):
            group=np.unique(k)
            picks=rng.integers(0,len(group),size=(100,len(group)))
            for i,row in enumerate(picks):
                for j in row:
                    slow[i].extend(y[k==group[j]])
    np.testing.assert_allclose(actual,[np.mean(rows,axis=0) for rows in slow],rtol=0,atol=1e-15)
    rejected(lambda:resample(keys*0,values,100,34))
    rejected(lambda:resample(keys,values+1,100,34))
    rng=np.random.default_rng(763)
    base=rng.integers(3,size=keys.shape)
    results={(t,a,c):rng.integers(3,size=keys.shape) for t in STEPS for a in ARMS for c in MODES}
    x=analyze(keys,base,results,200)
    assert x['episodes']==60 and x['paired']['family']==216 and len(x['stats'])==91
    for m,(z,d,b) in METHODS.items():
        for c in MODES:
            for lhs,rhs,label in ((z,None,'off_base'),(d,None,'small_base'),(b,None,'full_base'),
                                  (z,b,'off_full'),(d,b,'small_full'),(z,d,'off_small')):
                current=[]
                for t in STEPS:
                    q=results[t,lhs,c]
                    p=base if rhs is None else results[t,rhs,c]
                    delta=((q==0).sum()-(p==0).sum())/60*100
                    current.append(delta)
                    e=x['paired']['items'][f'{m}_{c}_{t}_{label}']
                    assert abs(e['pp']-delta)<1e-12
                    assert e['joint'][0]<delta<e['joint'][1]
                e=x['paired']['items'][f'{m}_{c}_change_{label}']
                assert abs(e['pp']-(current[-1]-current[0]))<1e-12
    y=analyze(keys,base,{k:base for k in results},100)
    assert all(e['joint'] is None and e['pp']==0 for e in y['paired']['items'].values())
    rejected(lambda:analyze(keys,base,dict(list(results.items())[:-1]),100))
    print('ONSET_TESTS',216,100)


if __name__=='__main__':
    test_all()
