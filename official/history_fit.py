"""Past-only initial-state multiplicities, diagnostic on held-forward original training legs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from dense_bag import N,tally,signature
from dense_exposure import BANK,PARENT,HISTORY,FIELDS,WIDTH,checked,digest

PIN={**HISTORY,88:'b1646cf7bb4a9818c729067b4ccab0eed4a87a998f870ec09de8dac4b234a095',
     92:'25c8d626cd0e35efffe3c2b8bba6a38a0d48012e393ec5bea1bad49a6e1d3bdc'}
MILD='7ae3ebb429a7f32d194d4cf3d35b00a710722f3e15a00d50461b550a40e5eaf3'
CELL='8478842733e995515c9be5bc87ccd10c860cb7ff97ca7bfb146150082dc5be01'
HALF=2000*32


def halves(resets,errors,width=WIDTH,nslots=N,cut=HALF):
    """Assign a completion to the OLD slot and the step BEFORE the next reset."""
    assert resets.ndim==2 and resets.shape[1]==2 and resets.dtype.kind in 'iu'
    key,slot=resets.T
    assert np.array_equal(key[:width],np.arange(width)) and np.all(key[1:]>key[:-1])
    assert slot.min()>=0 and slot.max()<nslots and key[-1]<(2*cut+1)*width
    order=np.argsort(key%width,kind='stable')
    right=order[1:]
    take=right>=width
    start=order[:-1][take]
    end=key[right[take]].astype(np.int64)-width
    assert len(start)==len(key)-width and np.all(key[start]<=end)
    assert np.all((end-key[start])%width==0)
    assert np.all((end-key[start])//width<350)
    ix=slot[start].astype(np.int64)
    def counts(t,q):
        code=(t>=cut*width).astype(np.int64)*nslots+q
        return np.bincount(code,minlength=2*nslots).reshape(2,nslots)
    total=counts(end,ix)
    assert errors.ndim==2 and errors.shape[1]==7 and np.isfinite(errors).all()
    e=errors[:,:4].astype(np.int64)
    assert (e==errors[:,:4]).all()
    t,b,i,s=e.T
    assert np.all(t[1:]>t[:-1]) and np.isin(s,[0,1]).all() and t.min(initial=0)>=0
    pos=np.searchsorted(key,t+width)
    assert (pos<len(key)).all() and (key[pos]==t+width).all()
    # In lane-sorted order the reset immediately before t+width must be b.
    before=np.full(len(key),-1,dtype=np.int64)
    before[right[take]]=start
    h=before[pos]
    assert (h>=0).all() and (key[h]==b).all() and (slot[h]==i).all()
    assert np.all((t-b)[s==0]==349*width)
    fail=counts(t,i)
    safety=counts(t[s==1],i[s==1])
    assert np.all(fail<=total)
    return np.stack((total,fail,safety),axis=-1)


def read(root,a,prev):
    assert a in (80,84,88,92,96,100)
    seed=76+(a-80)//2
    early=a<=84
    f=Path(f'reachgrowplain{a}.json' if early else f'SearchGrowplainS{seed}U4000.json')
    h=digest(f)
    if a in PIN:
        assert h==PIN[a]
    obj=json.loads(f.read_bytes())
    assert obj['bank']==BANK and obj['age']==a*1000
    if early:
        assert obj['source']=='growplain' and obj['seeds']==[seed,seed+1]
        source=obj['job']
        old,actor=obj['previous'],obj['actor']
        ranks=[dict(seed=s,record=r) for s,r in zip(obj['seeds'],obj['records'],strict=True)]
    else:
        source=f.stem
        old,actor=obj['parent'],obj['model']['sha']
        assert obj['stem']==source and obj['method']=='growplain' and obj['arm']=='control'
        assert obj['solver_faults']==0 and obj['entropy_on']==4000 and obj['entropy_off']==0
        assert obj['ticks']==2*HALF
        ranks=obj['ranks']
        assert [p['seed'] for p in ranks]==[seed,seed+1]
    assert prev is None or prev==old
    if a==84:
        assert actor==PARENT
    loc=root/source
    overall=np.zeros((N,3),dtype=np.int64)
    halves_total=np.zeros((2,N,3),dtype=np.int64)
    for r in ranks:
        s=r['seed']
        train=checked(loc/f'control-{s}.pt',r['record'])
        assert train['seed']==s and train['bank']==BANK and train['mode']=='control'
        slots=train['slots']
        assert list(slots['fields'])[:4]==['steps','completed','failed','safety']
        cells=slots['cells'].numpy()
        assert signature(cells)==CELL
        c=slots['counts']
        assert c.shape==(3,N,8) and not c[[0,2]].any()
        t=c[1,:,:4].numpy().astype(np.int64)
        assert t[:,0].sum()==2*HALF*WIDTH and (t>=0).all()
        assert np.all(t[:,1]>=t[:,2]) and np.all(t[:,2]>=t[:,3])
        overall+=t[:,1:]
        if not early:
            q=checked(loc/f'coverage-control-{s}.pt',r['coverage'])
            assert q['loss'] and q['n']==WIDTH and list(q['fields'])==FIELDS and q['ticks']==2*HALF
            rows=halves(train['draw_summary']['resets'].numpy(),q['rows'].numpy())
            assert np.array_equal(rows.sum(0),t[:,1:])
            assert rows.sum((0,1)).tolist()==[r['completed'],r['raw_failures'],r['safety']]
            halves_total+=rows
    if not early:
        assert np.array_equal(halves_total.sum(0),overall)
    return dict(file=f.name,sha=h,parent=old,actor=actor,totals=overall.sum(0).tolist(),
                split=None if early else halves_total.sum(1).tolist()),cells%5,overall,halves_total


def label(z):
    assert z.shape[0]==2 and z.ndim==3 and z.shape[2]==3 and z.dtype.kind=='i'
    n,f,s=z.transpose(2,0,1)
    assert np.all((s>=0)&(s<=f)&(f<=n))
    cnt=n.sum(0)
    err=f.sum(0)
    full=err*(cnt-err)
    den=cnt*(cnt-1)
    within=(f*(n-f)).sum(0)
    wden=(n*(n-1)).sum(0)
    between=f[0]*(n[1]-f[1])+f[1]*(n[0]-f[0])
    assert np.array_equal(within+between,full)
    assert np.array_equal(wden+2*n[0]*n[1],den)
    return dict(all=(full,den),same=(within,wden),cross=(between,den-wden),
                failure=(err,cnt),safety=(s.sum(0),cnt))


def choices(task,end,hits):
    assert end in (88,92,96,100)
    past=list(range(80,end,4))
    assert sorted(hits)==past
    windows={'frozen':past[:2],'recent':past[-2:],'cumulative':past}
    out={'base':np.ones(len(task),np.int64)}
    for key,ages in windows.items():
        n,f,_=sum(hits[j] for j in ages).T
        out[key]=tally(task,n,f,1)
    if end==88:
        assert all(np.array_equal(out[k],out['frozen']) for k in windows)
    return out,windows


def describe(mask,attrs,laws):
    """Target shares within this task. Missing pairs keep their mass instead of disappearing."""
    t={k:a[mask] for k,a in laws.items()}
    p={k:m/m.sum() for k,m in t.items()}
    ref=p['frozen']
    res=dict(slots=int(mask.sum()),groups={},measures={})
    for k,m in t.items():
        assert m.sum()==len(m)*(1+(k!='base'))
        res['groups'][k]=dict(added=int((m>1).sum()),moved=.5*float(np.abs(p[k]-ref).sum()),
                              equivalents=float(1/(p[k]@p[k])))
    for name,(num,den) in attrs.items():
        a,b=num[mask],den[mask]
        good=b>0
        assert (a>=0).all() and np.all(a<=b)
        x=a/np.maximum(1,b)
        maxscore=.5 if name in ('all','same','cross') else 1.
        assert np.all(x<=maxscore)
        out={}
        for k,m in t.items():
            pos=m>1
            diff=p[k]-ref
            unknown=diff[~good]
            value=float(p[k]@x)
            shift=float(diff@x)
            out[k]=dict(value=value,missing=float(p[k][~good].sum()),
                        coverage=float(x[pos].sum()/x.sum()) if x.sum()>0 else None,
                        delta=shift,range_missing=[shift+maxscore*np.minimum(unknown,0.).sum(),
                                                   shift+maxscore*np.maximum(unknown,0.).sum()])
        res['measures'][name]=dict(defined=int(good.sum()),pooled=[int(a.sum()),int(b.sum())],by=out)
    return res


def trial(task,end,hits,z):
    laws,windows=choices(task,end,hits)
    attrs=label(z)
    return dict(fit=windows,signature={k:signature(v) for k,v in laws.items()},
                tasks=[describe(task==i,attrs,laws) for i in range(5)])


def measure(path,last):
    assert last in (92,96,100)
    result=dict(bank=BANK,cells=CELL,inputs={},windows={})
    hits={}
    prev=None
    for a in range(80,last+1,4):
        data,t,c,z=read(path/'target20/search',a,prev)
        prev=data['actor']
        result['inputs'][a]=data
        if a>=88:
            row=trial(t,a,hits,z)
            assert row['signature']['frozen']==MILD
            result['windows'][a]=row
        hits[a]=c
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(measure(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
