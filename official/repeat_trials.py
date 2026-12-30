"""Full-bank reproduction by archived outcome, keeping fresh repeated draws apart from new trials."""
from pathlib import Path
import sys,hashlib,json
import torch
import numpy as np
from case_card import value,original
from case_original import collect
from ease_check import unpack,panel

SRC=Path(__file__).resolve().parent
REVIEW={'caseHistory119.json':'42d2fc9890d6c10b063f367912ac88363ef32567915549e5987cafdf92052ee0',
        'fall120.json':'c8ba6ee62f17792d0682b17093200a3ea725e3d0827c39f27369de3f6e0ca877',
        'ease_check.py':'8a03fccaa6d0f367659a7144d580f39c67fa81203db7aabe56bde6ff54270309'}


def group(a,b):
    assert a.ndim==b.ndim==1 and len(a)==len(b)
    assert np.all((a>=0)&(a<=5)&(b>=0)&(b<=5))
    return np.bincount(6*a.astype(int)+b,minlength=36).reshape(6,6)


def paired(ids,a,b):
    """Two fresh executions per trial. For every trial average over OTHER same-slot trials."""
    assert ids.shape==a.shape==b.shape and ids.ndim==1
    u,j,c=np.unique(ids,return_inverse=True,return_counts=True)
    use=c[j]>1
    w=((a!=0).astype(float)+(b!=0).astype(float))*.5
    mass=np.bincount(j,weights=w,minlength=len(u))
    x=w[use]
    y=(mass[j[use]]-x)/(c[j[use]]-1)
    assert ((y>=0)&(y<=1)).all() and abs(x.sum()-y.sum())<1.e-8
    cross=x*(1-y)+(1-x)*y
    same=((a!=0)^(b!=0))[use]
    together=((a!=0)&(b!=0))[use]
    np.testing.assert_allclose(2*x.sum(),2*together.sum()+same.sum())
    np.testing.assert_allclose(2*x.sum(),2*(x*y).sum()+cross.sum())
    return dict(slots=(c>1).sum(),n=use.sum(),failure=x.sum(),same=same.sum(),
                other=cross.sum(),both_same=together.sum(),both_other=(x*y).sum())


def profile(old,r,sid,steps,mask):
    sub=r[mask]
    x=old[mask]
    y=sub[:,0]
    z=sub[:,1]
    t=steps[mask]
    assert t.shape==sub.shape and (t>=1).all() and (t<=375).all()
    p=group(y,z)
    eq=(y==z)
    both=(y!=0)&(z!=0)
    matched=(x==y)&(x==z)
    count=np.bincount((y!=0).astype(int)+(z!=0),minlength=3)
    assert count.sum()==len(x) and count[2]==both.sum() and count[0]==p[0,0]
    assert count[1]==p[0,1:].sum()+p[1:,0].sum()
    return dict(n=len(x),slots=len(np.unique(sid[mask])),out=count,exact=matched.sum(),
                repeat_class=eq.sum(),repeat_step=(eq&(t[:,0]==t[:,1])).sum(),
                same_fail=(both&eq).sum(),both_time=(both&eq&(t[:,0]==t[:,1])).sum(),
                repeat=p,old_first=group(x,y),old_second=group(x,z))


def records(root,z):
    d,meta=collect(root)
    for key,arr in [('sid',d['slotid']),('old',d['a'][...,6]),('selected',(d['a'][...,6]==1)&(d['n'][...,6]==1))]:
        np.testing.assert_array_equal(arr.ravel(),z[key])
    trials=original(d)
    data=np.zeros(len(z['old']),int)-1
    rare=np.zeros(len(z['old']),int)
    for idx,v in trials.items():
        j=np.ravel_multi_index(idx,(5,8,2560))
        assert data[j]==-1 and z['old'][j]==v['code'] and z['task'][j]==v['task']
        data[j]=v['witness']
        rare[j]=v['rare'] or 0
    assert np.array_equal(data>=0,z['old']>0)
    return data,rare


def compute(z,proof,root):
    for f,h in REVIEW.items():
        assert hashlib.sha256((SRC/f).read_bytes()).hexdigest()==h
    path=SRC/'ease120formal.json'
    raw=json.loads(path.read_bytes())
    assert value(proof)==raw['proof'] and proof['phase']=='formal'
    assert value(panel(z,np.ones(len(z['old']),bool)))==raw['panels']['all']
    witness,rare=records(root,z)
    r=z['out'][:,[0,2]].astype(int)
    steps=z['step'][:,[0,2]]
    old=np.where((z['old']==1)&~z['selected'],5,z['old'])
    sid=z['sid']
    prev=old!=0
    assert np.bincount(witness[prev]).tolist()==[292,55,4,8,37]
    assert np.unique(sid[prev]).size==314 and prev.sum()==396 and len(r)==102400
    fall=json.loads((SRC/'fall120.json').read_bytes())
    subset=np.array([int(k[1:]) for k in fall['rows']])
    drop=np.isin(rare,subset)
    wrist=np.isin(rare,[2,6,8])
    assert drop.sum()==23 and wrist.sum()==13 and not np.any(drop&wrist)
    assert np.all(witness[drop|wrist]==4) and (old[drop]==2).all()
    masks=dict(all=np.ones(len(old),bool),fail=prev,drop=drop,wrist=wrist,
               rest=prev&~(drop|wrist),single=prev&(witness==4)&~(drop|wrist),
               no_old=prev&(witness>0))
    masks.update({'f'+str(k):old==k for k in range(6)})
    masks.update({'t'+str(k):z['task']==k for k in range(5)})
    masks.update({'w'+str(k):witness==k for k in range(5)})
    masks.update({f'R{k:02d}':rare==k for k in range(1,14)})
    success=np.unique(sid[(r==0).any(1)])
    seen=np.isin(sid,success)
    rows={}
    pair={}
    for k,m in masks.items():
        row=profile(old,r,sid,steps,m)
        row['seen']=seen[m].sum()
        row['slots_seen']=len(np.unique(sid[m&seen]))
        rows[k]=row
        if k=='all' or k.startswith('t'):
            pair[k]=paired(sid[m],*r[m].T)
    for collection,dest in [([f'f{i}' for i in range(6)],'all'),([f't{i}' for i in range(5)],'all'),
                            (['drop','wrist','rest'],'fail'),([f'w{i}' for i in range(5)],'fail')]:
        for key in ['n','repeat','old_first','old_second','out','seen','same_fail','exact','both_time']:
            np.testing.assert_equal(sum(rows[q][key] for q in collection),rows[dest][key])
    np.testing.assert_equal(raw['panels']['all']['cross']['02'],rows['all']['repeat'])
    np.testing.assert_equal(rows['all']['old_first'].sum(1),rows['all']['old_second'].sum(1))
    for key in pair['all']:
        np.testing.assert_allclose(sum(pair[f't{i}'][key] for i in range(5)),pair['all'][key])
    assert rows['single']['n']==1 and pair['all']['n']==102400-8383
    return value(dict(proof=dict(review=REVIEW,log=proof['log'],source=proof['source'],
                                 results=hashlib.sha256(path.read_bytes()).hexdigest()),rows=rows,pair=pair))


if __name__=='__main__':
    torch.set_num_threads(2)
    root,lab=map(Path,sys.argv[1:3])
    d=compute(*unpack(root,lab,'formal','a','0'),root)
    with Path(sys.argv[3]).open('x') as f:
        json.dump(d,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    print(d['pair']['all'])
    for k in ['fail','all','wrist','drop','single','rest','no_old']:
        print(k,{a:x for a,x in d['rows'][k].items() if not isinstance(x,list) or a=='out'})
