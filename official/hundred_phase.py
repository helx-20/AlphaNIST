"""Outcome and time transitions at native and 0.6 noise for continuing P, M, MR lines."""
import json,sys
from pathlib import Path
import numpy as np
from force_panel import digest,types,TASKS,verify,FLAGS,batch,check_slots
from fixed_five import SEEDS

NAMES=('success','contact_1','contact_2_5','contact_6_8','contact_9_32','contact_33_plus','other_safety','timeout')
ARMS=('P','M','MR')
EARLY=('plain','mildbag','backmild')
LATE=('plain','stayfresh','stayback')
PIN='53144508944607ffdbb61368f4768507409648ba2482230c4b73476dba29434f'


def code(k,m,scale):
    arms=EARLY if k==88 else LATE
    prefix=({88:'u97',92:'v97',96:'c103',100:'v103'} if scale else
            {88:'w88',92:'w92',96:'h96',100:'h100'})[k]
    if not scale and m=='P' and k==92:
        prefix='s'+str(k)
    return prefix+arms[ARMS.index(m)]+str(k)


def mode(flags,clock):
    base=types(flags,clock)
    extra=np.where(clock<=8,0,np.where(clock<=32,1,2))
    y=base+np.where(base>=4,2,np.where(base==3,extra,0))
    assert np.array_equal(y==7,base==5) and np.array_equal(y==0,base==0)
    assert np.array_equal((y>=1)&(y<=5),flags[...,1].astype(bool))
    return y


def single(root,row,name,reference):
    path=root/'fiveBanks'/str(row['seed'])/(name+'.json')
    proof=row['models'][name]
    assert digest(path)==proof['record']
    pack=json.loads(path.read_bytes())['trials']
    assert len(pack)==8 and len(row['initial'])==8
    for i,z in enumerate(pack):
        assert z['seed']==row['seed']+i and z['factor']==.9 and z['flags']==FLAGS
        assert z['initial']==row['initial'][i] and z['sha']==proof['sha']
        assert z['task']==[z['names'].index(t) for t in TASKS for _ in range(512)]
        assert z['lane']==list(range(2560))
    slots=batch([r['slots'] for r in pack])
    if reference is not None:
        np.testing.assert_array_equal(slots,reference)
    x=mode(np.array([r['outcome'] for r in pack]),np.array([r['length'] for r in pack]))
    z=batch(x)
    assert (z==0).sum(1).tolist()==proof['by_task']
    assert ((z>0)&(z<7)).sum(1).tolist()==proof['safety'] and (z==7).sum(1).tolist()==proof['timeout']
    return z,slots


def counts(x):
    return np.stack([(x==i).sum((0,2)) for i in range(len(NAMES))])


def delta(a,b):
    assert a.shape==b.shape and a.ndim==3
    z=np.stack([np.bincount((8*u+v).ravel(),minlength=64).reshape(8,8)
                for u,v in zip(a.transpose(1,0,2),b.transpose(1,0,2),strict=True)])
    assert np.array_equal(z.sum(2).T,counts(a)) and np.array_equal(z.sum(1).T,counts(b))
    win=z[:,1:,0].sum()
    loss=z[:,0,1:].sum()
    assert win-loss==int((b==0).sum())-int((a==0).sum())
    return dict(task_tables=z.tolist(),rescued=int(win),lost=int(loss),net=int(win-loss))


def persist(x):
    assert x.ndim==4
    common=(x>0).all(0)
    c=((x>=1)&(x<=5)).all(0)
    same=(x==x[0]).all(0)
    result=dict(all_failed=int(common.sum()),always_contact=int(c.sum()),
                always_first=int((x==1).all(0).sum()),always_outside_or_abnormal=int((x==6).all(0).sum()),
                always_timeout=int((x==7).all(0).sum()),same=int((common&same).sum()),
                per_task=common.sum((0,2)).tolist())
    result['mixed']=result['all_failed']-result['always_contact']-result['always_outside_or_abnormal']-result['always_timeout']
    assert result['mixed']>=0 and result['always_contact']>=result['always_first']
    return result


def investigate(root,end,hold=None):
    assert end in (96,100)
    ages=list(range(88,end+1,4))
    refs={}
    def read(name):
        if name not in refs:
            refs[name]=(json.loads(Path(name).read_bytes()),digest(Path(name)))
            verify(refs[name][0])
        return refs[name][0]
    ref=read('coolScaleCheck103.json')
    assert refs['coolScaleCheck103.json'][1]==PIN
    slots=[None]*5
    groups={}
    for scale in (True,False):
        out={}
        for k in ages:
            doc=read(('hundredScaleCheck103.json' if k==100 else 'coolScaleCheck103.json')
                       if scale else f'hundredPoint{k}.json')
            assert (doc.get('scale',1)==(.6 if scale else 1))
            row=out[k]={}
            for m in ARMS:
                name=code(k,m,scale)
                assert name in doc['order'],(name,doc['order'])
                x=[]
                for i,r in enumerate(doc['records']):
                    assert r['seed']==SEEDS[i] and all(r[j]==ref['records'][i][j] for j in ('initial','slots','bank'))
                    v,slots[i]=single(root,r,name,slots[i])
                    x.append(v)
                row[m]=np.stack(x)
                assert int((row[m]==0).sum())==doc['totals'][name]['success']
        check_slots(np.stack(slots))
        if hold is not None:
            hold['scaled' if scale else 'native']=out
            hold['slots']=np.stack(slots)
        groups['scaled' if scale else 'native']=dict(
            counts={a:{m:counts(x).tolist() for m,x in r.items()} for a,r in out.items()},
            training={a:{m:delta(r[m],r['MR']) for m in ('P','M')} for a,r in out.items()},
            checkpoints={str(i)+'_'+str(j):delta(out[i]['MR'],out[j]['MR']) for i in ages for j in ages if i<j},
            persistence={m:persist(np.stack([r[m] for r in out.values()])) for m in ARMS})
    assert len(slots)==5
    return dict(end=end,ages=ages,labels=NAMES,tasks=TASKS,refs={k:h for k,(_,h) in refs.items()},groups=groups)


if __name__=='__main__':
    print(json.dumps(investigate(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=2))
