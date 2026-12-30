"""Keep the 100k diagnostic shortlist fixed, re-read outcomes with the original trial pairing."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from case_original import collect,read_record,HOME,CODES,SMALL,SEEDS,verify,digest,load_reviews

TAGS=('P','DR','A')
ARMS=('plain','backdeep','stepwise')
AGES=(100,104,108,112,116)
IDX=(0,4,6)
LOCK={'caseCount119.json':'fe5153ee76abb24d9102a4d85d96bc18a26aac6f9d26b86f34ee5f03fc090f4f',
      'caseHistory119.json':'42d2fc9890d6c10b063f367912ac88363ef32567915549e5987cafdf92052ee0'}
PATTERNS={'pinch':(2,6),'y':(8,),'x':(1,4,5,9,10,11,13),'late':(12,)}


def pair(x,y):
    assert x.shape==y.shape and x.dtype.kind==y.dtype.kind=='i'
    assert (0<=x).all() and (x<5).all() and (0<=y).all() and (y<5).all()
    q=np.bincount((5*x+y).ravel(),minlength=25).reshape(5,5)
    n=int(q[1:,0].sum())
    m=int(q[0,1:].sum())
    r=int(q[1:,1:].sum())
    assert r+n==int((x!=0).sum()) and r+m==int((y!=0).sum())
    assert n-m==int((y==0).sum()-(x==0).sum())
    return dict(table=q.tolist(),recover=n,loss=m,repeat=r,delta=n-m,failed=r+m)


def partition(z,archive):
    fail=z['a'][...,6]>0
    num=fail.ravel().nonzero()[0]
    assert len(num)==396
    slots=z['slotid'].ravel()
    assert slots.shape==(102400,) and len(np.unique(slots))==37530
    tags=np.full(len(slots),-1,int)
    groups={}
    counts=archive['caseCount119.json']
    assert len(counts['detail'])==len(num)
    for j,(r,t) in enumerate(zip(counts['detail'],num,strict=True)):
        assert r['number']==j+1 and int(r['code'])==z['a'][...,6].ravel()[t]
        assert int(r['length'])==z['n'][...,6].ravel()[t]
        tags[t]=r['witness']
        if tags[t]==4:
            groups.setdefault(r['rare'],[]).append(int(t))
    assert sorted(groups)==sorted(sum(PATTERNS.values(),()))
    assert np.bincount(tags+1).tolist()==[102004,292,55,4,8,37]
    for i,ii in groups.items():
        si=slots[ii[0]]
        np.testing.assert_array_equal(np.flatnonzero(slots==si),ii)
        d=archive['caseHistory119.json']['rows'][i-1]
        assert d['id']==i and d['attempts']==len(ii) and d['bank']==si//8192+1
    assert len(np.unique(slots[tags==4]))==11
    return tags.reshape(fail.shape),groups


def describe(ref,age,out,steps,tags,groups):
    assert age in AGES and len(groups)==11
    assert ref.shape==out.shape==steps.shape==(5,8,2560,3)
    assert np.all(steps>0) and np.all(steps<=375)
    assert sorted(groups)==sorted(sum(PATTERNS.values(),()))
    assert tags.shape==ref.shape[:3]
    np.testing.assert_array_equal(tags>=0,ref[...,2]>0)
    np.testing.assert_array_equal(np.sort(np.concatenate([np.asarray(x) for x in groups.values()])),np.flatnonzero(tags==4))
    if age==100:
        np.testing.assert_array_equal(ref,out)
    signals={}
    for j,t in enumerate(TAGS):
        y=out[...,j]
        cells=pair(ref[...,j],y)
        trials=y.ravel()
        work=steps[...,j].ravel()
        cohort={f'R{i:02d}':dict(results=trials[idx].tolist(),n=work[idx].tolist()) for i,idx in sorted(groups.items())}
        hist=np.stack([np.bincount(y[tags==a],minlength=5) for a in range(-1,5)])
        assert hist.sum(1).tolist()==[102004,292,55,4,8,37]
        assert hist.sum(0).tolist()==np.bincount(trials,minlength=5).tolist()
        assert hist[-1].tolist()==np.bincount([q for row in cohort.values() for q in row['results']],minlength=5).tolist()
        if t=='A':
            assert cells['recover']==hist[1:,0].sum() and cells['loss']==hist[0,1:].sum()
            assert cells['delta']==396-cells['failed']
        if age==100:
            assert cells['recover']==cells['loss']==hist[-1,0]==0
        signals[t]=dict(own=cells,against_A100=hist.tolist(),ids=cohort)
    return signals


def run(root,age):
    assert age in AGES
    files=dict(LOCK)
    def get(name):
        h=digest(HOME/name)
        assert files.setdefault(name,h)==h
        return json.loads((HOME/name).read_bytes())
    archive={k:get(k) for k in LOCK}
    z,proof=collect(root)
    assert archive['caseHistory119.json']['prior']==proof
    tags,groups=partition(z,archive)
    ref=z['a'][...,list(IDX)]
    old=get('sevenScaleCheck97.json')
    assert old==load_reviews()[0]
    new=old if age==100 else get(f'roadScaleCheck{age}.json')
    verify(new)
    assert new['trials']==102400 and new['slots']==37530 and new['scale']==.6
    if age==100:
        keys=[SMALL[i] for i in IDX]
    else:
        keys=['v117'+x+str(age) for x in ARMS]
        assert keys==new['order'][1:]
    labels=[]
    timing=[]
    hashes=[]
    for i,(s,row,q) in enumerate(zip(SEEDS,new['records'],old['records'],strict=True)):
        assert s==row['seed'] and all(row[k]==q[k] for k in ('seed','bank','initial','slots'))
        val=[]
        ns=[]
        for j,name in enumerate(keys):
            p,y,n,a,h=read_record(root,row,name,z['slot'][i],z['tag'][i],1,z['p'][i])
            hashes.append(h)
            val.append(a)
            ns.append(n)
            if age==100:
                np.testing.assert_array_equal(y,z['y'][i,:,:,IDX[j],:])
                np.testing.assert_array_equal(n,z['n'][i,:,:,IDX[j]])
        labels.append(np.stack(val,-1))
        timing.append(np.stack(ns,-1))
    out=np.stack(labels)
    steps=np.stack(timing)
    assert len(set(hashes))==15
    rows=describe(ref,age,out,steps,tags,groups)
    for t,key in zip(TAGS,keys,strict=True):
        assert rows[t]['own']['failed']==102400-new['totals'][key]['success']
    return dict(ages=AGES,age=age,files=files,categories=CODES,trials=102400,slots=37530,
          patterns=PATTERNS,order=TAGS,source=hashes,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,sort_keys=True))
