"""Closed, disjoint groups of original failures and per-panel tests on exactly those trials."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from case_history import inputs,inspect
from persistent_trials import collect,original,newer,value
from case_original import digest,SMALL,FULL,HOME

PINS={'caseCount119.json':'fe5153ee76abb24d9102a4d85d96bc18a26aac6f9d26b86f34ee5f03fc090f4f',
      'caseHistory119.json':'42d2fc9890d6c10b063f367912ac88363ef32567915549e5987cafdf92052ee0',
      'fall120.json':'c8ba6ee62f17792d0682b17093200a3ea725e3d0827c39f27369de3f6e0ca877',
      'releaseSet120.json':'c3372a104c328e24335a90e62eba00c994eff4374f7ec948b4862418fdfdb54b',
      'wrist120formal.json':'4c506a2a6694a3708767921ac86d6c62bd789f1955815504882f091fd7d29d42',
      'persistent_trials.py':'fbcfe2d3c1e0d854b8bb9a9426cdfb0b5bfce434e29e7aa3f9dcc7b064cce9ce'}
KEYS=['edge','sensitive','rod','plug','other','old_success']
AGES=(104,108,112,116)


def split(z):
    files={}
    for k,h in PINS.items():
        assert digest(HOME/k)==h
        if k.endswith('.json'):
            files[k]=json.loads((HOME/k).read_bytes())
    labels=original(z)
    saved=files['caseCount119.json']['detail']
    assert len(labels)==len(saved)==396
    bad=files['fall120.json']['rows']
    wrist=files['wrist120formal.json']['comparisons']
    impact=files['releaseSet120.json']['evaluation']['force']
    falls={u['case'] for q in bad.values() for u in q}
    for k,tip in [('R02',26),('R06',26),('R08',3)]:
        assert [wrist[k][str(level)]['first']['total']['counts'][0] for level in [0,tip,31]]==[0,32,0]
    new=set(impact['fail_ids'])
    assert len(new)==impact['old_force_same']==8
    x=np.full(z['slot'].shape,5,np.int8)
    ids=np.zeros_like(x,dtype=int)
    for idx,r in labels.items():
        f=r['number']
        ref=saved[f-1]
        assert (ref['number'],ref['anon'],ref['witness'],ref['rare'])==(f,r['anon'],r['witness'],r['rare'])
        m=(f in falls,r['rare'] in [2,6,8],f in new and r['task']==3,f in new and r['task']==4)
        assert sum(m)<=1
        j=m.index(True) if any(m) else 4
        x[idx]=j
        ids[idx]=f
        if j in (0,1):
            assert r['witness']==4
        if j in (2,3):
            assert r['witness']!=4
    g=z['slotid']
    assert np.array_equal(x!=5,z['a'][...,6]!=0)
    assert np.bincount(x.ravel()).tolist()==[23,13,6,2,352,102004]
    assert [len(np.unique(g[x==j])) for j in range(5)]==[7,3,1,1,302]
    assert len(np.unique(g[x<4]))==12
    assert not np.isin(g[x>=4],g[x<4]).any()
    assert np.amax(ids)==396
    return x.ravel(),[sorted(ids[x==j].tolist()) for j in range(4)]


def score(x,y):
    assert np.issubdtype(x.dtype,np.integer)
    assert np.issubdtype(y.dtype,np.integer) and y.ndim==1 and x.shape==y.shape
    assert len(x)>0 and 0<=x.min() and x.max()<6 and y.min()>=0 and y.max()<=4
    hist=np.bincount(5*x.astype(int)+y,minlength=30).reshape(6,5)
    assert np.array_equal(hist.sum(1),np.bincount(x,minlength=6))
    fail=hist[:,1:].sum(1)
    lifted=int(hist[:4,0].sum())
    recovered=int(hist[4,0])
    new=int(fail[5])
    assert fail.sum()==(x!=5).sum()-lifted-recovered+new
    return dict(table=hist,clue_lift=lifted,other_lift=recovered,new=new,
                fail=int(fail.sum()),nonclue=int(fail[4:].sum()))


def calc(root,age):
    assert age in AGES
    z,r=collect(root)
    x,f=split(z)
    prior=json.loads((HOME/'caseHistory119.json').read_text())
    former,records,seals=inspect(root,z,inputs())
    assert records==prior['records'] and r==prior['prior'] and seals==prior['tables']
    hist={key:score(x,y.ravel()) for key,y,_ in former}
    assert len(hist)==67 and sum(q['table'][2,0] for q in hist.values())==10
    present={k:score(x,z['a'][...,j].ravel()) for j,k in enumerate(SMALL+FULL)}
    assert len(present)==14
    assert present[SMALL[6]]['fail']==396
    chain={}
    refs={}
    for k in AGES:
        if k>age:
            break
        later,h=newer(root,z,k)
        chain[str(k)]={name:score(x,later[:,j]) for j,name in enumerate(['P','DR','A'])}
        refs[str(k)]=h
    out=value(dict(types=KEYS,ids=f,ages=refs,history=hist,current=present,future=chain,
                   pins=PINS,original=SMALL[6],controls=SMALL,full=FULL))
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(calc(Path(sys.argv[1]),int(sys.argv[2])),separators=(',',':'),allow_nan=False,sort_keys=True))
