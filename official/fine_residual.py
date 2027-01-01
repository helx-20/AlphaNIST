"""Diagnostics only. The per-trial oracle uses future labels and cannot be an evaluated policy."""
import sys
from pathlib import Path
import json
import numpy as np
from fine_panel import ORDER, SEEDS, TASKS, CARDS, verify, released, digest, classes

SCOPES={'near':[1,4,3],'all':[0,2,1,4,3]}


def summary(y):
    assert y.ndim==2 and y.shape[1] in (3,5) and np.isin(y,range(4)).all()
    f=y!=0
    each=f.sum(0)
    code=f.astype(np.int64)@(2**np.arange(y.shape[1]))
    hist=np.bincount(code,minlength=2**y.shape[1])
    common=(y!=0).all(1)
    same=[int((y==k).all(1).sum()) for k in range(1,4)]
    multi=int(common.sum())-sum(same)
    assert hist.sum()==len(y) and hist[-1]==common.sum() and multi>=0
    assert all(sum(hist[j] for j in range(len(hist)) if j&(1<<i))==a for i,a in enumerate(each))
    return dict(n=len(y),fail=each.tolist(),pattern=hist.tolist(),all_fail=int(hist[-1]),
                same=same,mixed=multi,best=int(each.min()))


def analyze(y):
    assert y.shape==(5,5,4096,5)
    out={}
    for key,ix in SCOPES.items():
        z=np.take(y,ix,axis=-1)
        tasks=[summary(a.reshape(-1,len(ix))) for a in z.transpose(1,0,2,3)]
        whole=summary(z.reshape(-1,len(ix)))
        for k in ('fail','n','pattern','same','all_fail','mixed'):
            assert np.array_equal(whole[k],np.sum([a[k] for a in tasks],axis=0)), k
        oracle=sum(a['best'] for a in tasks)
        assert whole['all_fail']<=oracle<=whole['best']
        out[key]=dict(whole=whole,tasks=tasks,task_best=oracle,index=ix)
    assert out['all']['whole']['all_fail']<=out['near']['whole']['all_fail']
    return out


def read(root):
    f=Path('fineCheck139.json')
    d=released(f)
    verify(d)
    assert tuple(d['order'])==ORDER and tuple(d['tasks'])==TASKS
    assert [d['scale'][k] for k in ORDER]==[1.,.5,.6,.4,.45]
    y=np.empty((5,5,4096,5),dtype=np.int8)
    for j,seed in enumerate(SEEDS):
        r=d['records'][j]
        assert r['seed']==seed
        for q,name in enumerate(ORDER):
            trial=root/'fiveBanks'/str(seed)/(name+'.json')
            assert digest(trial)==r['models'][name]['record'] and r['logs'][name]['gpu']==CARDS[j]
            data=json.loads(trial.read_bytes())['trials']
            sig=[(x['initial'],x['seed'],x['lane'],x['slots'],x['flags'],x['task']) for x in data]
            if q==0: first=sig
            assert first==sig and len(data)==8
            raw=np.asarray([x['outcome'] for x in data])
            assert raw.shape==(8,2560,5)
            y[j,...,q]=classes(raw.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
            assert np.count_nonzero(y[j,...,q]==0)==r['models'][name]['success']
    for q,name in enumerate(ORDER):
        assert [np.bincount(t.ravel(),minlength=4).tolist() for t in y[...,q].transpose(1,0,2)]==d['counts'][name]
    result=analyze(y)
    assert result['near']['whole']['all_fail']==d['common_failures']
    return dict(source=digest(f),order=list(ORDER),tasks=list(TASKS),**result)


if __name__=='__main__':
    print(json.dumps(read(Path(sys.argv[1])),indent=2,allow_nan=False))
