"""Independent checks of coefficients, matched draws, device alignment and panel reader."""
import copy
from unittest.mock import patch
from pathlib import Path
import numpy as np
import early_late as m


def expect_error(fn,*a):
    try:
        fn(*a)
    except AssertionError:
        return
    raise AssertionError('expected rejection')


def check_stats():
    rng=np.random.default_rng(487)
    y=rng.integers(0,8,size=(4,5,5,17,5))
    y[:,m.SAME,...,4]=y[:,m.SAME,...,0]
    slots=rng.integers(0,10,size=(5,5,17))
    d=m.stats(y,slots,100)
    s,c=[np.moveaxis(x[...,:4],-1,0).astype(int) for x in [y==0,(y>=1)&(y<=5)]]
    expected=np.stack([s[1]-s[0],s[3]-s[2],s[3]-s[2]-s[1]+s[0],
                       c[0]-c[1],c[2]-c[3],c[2]-c[3]-c[0]+c[1]],axis=-1).mean(0)
    np.testing.assert_array_equal(m.encode(y),expected)
    r=np.random.default_rng(m.SEED)
    draws=np.zeros((5,100,6))
    for i,row in enumerate(slots):
        for j,v in enumerate(row):
            parts=np.unique(v)
            picks=r.choice(parts,(100,len(parts)))
            for k,p in enumerate(picks):
                w=(p[:,None]==v).sum(0)
                draws[i,k]+=np.average(expected[i,j],axis=0,weights=w)/5
    np.testing.assert_allclose(draws,m.strata(expected,slots,100,m.SEED),atol=1e-13)
    for i,item in enumerate(d['items'].values()):
        banks=[2,4] if i>=6 else list(range(5))
        a=expected[banks,...,i%6].mean()*100
        b=draws[banks,...,i%6].mean(0).std(ddof=1)*100
        np.testing.assert_allclose([item['pp'],item['se']],[a,b],atol=1e-13)
    assert all(z['joint'] is None for z in m.stats(y*0,slots,100)['items'].values())
    y[0,2,0,0,4]=(y[0,2,0,0,4]+1)%8
    expect_error(m.encode,y)


def panel(idx):
    api=m.midway_panel if idx else m.lead_panel
    names=['E','Z','MR'] if idx else ['MR','T24']
    keys={api.at(85,n)[0]:n for n in names}
    d=dict(at=85000,slots=37530,trials=102400,tasks=m.f.TASKS,records=[],
          training={k:dict(sha=n) for k,n in keys.items()},
          totals={k:dict(by_task=[20480]*5) for k in keys})
    for i,s in enumerate(m.f.SEEDS):
        d['records'].append(dict(seed=s,initial=[i]*8,
              logs={k:dict(gpu=1 if idx else m.MIXED[i]) for k in keys},
              files={k:m.midway_panel.early.evaluation(85,n,s) for k,n in keys.items()} if idx else {},
              models={k:dict(sha=n,record=i) for k,n in keys.items()}))
    return d


def check_read():
    root=Path('.')
    blank=np.zeros((5,4096),int)
    a=panel(0)
    b=panel(1)
    k=m.lead_panel.at(85,'MR')[0]
    with patch.object(m.lead_panel,'report',return_value=a),patch.object(m.midway_panel,'report',return_value=b), \
         patch.object(m.f,'check_slots'),patch.object(m.f,'digest',return_value='abc'), \
         patch.object(m.f,'single',return_value=(blank,blank)):
        x=m.load_pair(root,85)
        assert x[1].shape==(5,5,4096,5)
        for key,path,value in [('initial',None,[9]*8),('logs','gpu',0),('models','record',88),('models','sha','bad')]:
            row=b['records'][2]
            prev=copy.deepcopy(row[key])
            if path is None:
                row[key]=value
            else:
                row[key][k][path]=value
            expect_error(m.load_pair,root,85)
            row[key]=prev
    print('reader, crossed effects, paired bootstrap and mismatches passed')


if __name__=='__main__':
    check_stats()
    check_read()
