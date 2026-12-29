"""How many future training failures were visible with fewer historical attempts per slot?"""
from pathlib import Path
import json,sys
import numpy as np
import torch
from force_forward import (HISTORY,PINS,OUTCOMES,OLD,FORCE,WEIGHTS,labels,profiles,load_future,
                           collect,checked,probability,fingerprint,allocation,digest,signature)

DRAWS=(1,2,4,8,16,32)
EVENTS=(*OUTCOMES,'force','failure')


def avoid(n,count,k):
    """Without replacement from a fixed historical record. If fewer than k, take the census."""
    assert n.shape==count.shape and n.min()>0 and np.all((count>=0)&(count<=n))
    assert n.dtype.kind in 'iu' and count.dtype.kind in 'iu' and type(k) is int and k>0
    n,count=n.astype(np.int64),count.astype(np.int64)
    p=np.ones_like(n,float)
    for step in range(k):
        p*=np.where(n<=step,1.,np.maximum(n-count-step,0)/np.maximum(n-step,1))
    return p


def chances(n,f,c,k):
    """At least one matching failure, and the subset also including a success."""
    assert np.all(c<=f) and np.all(f<=n)
    hit=1.-avoid(n,c,k)
    both=hit-avoid(n,n-f,k)+avoid(n,n-f+c,k)
    assert np.all((both>=-1.e-12)&(both<=hit+1.e-12))
    return np.stack([hit,np.clip(both,0,hit)],axis=1)


def extend(v):
    return np.column_stack([v,v[:,:3].sum(1),v.sum(1)])


def analyze(task,old,plans,laws,future):
    n,f=old[:,1],old[:,2]
    assert n.min()>1 and (f<=n).all()
    cnt=extend(labels(old))
    assert np.array_equal(cnt[:,-1],f)
    cov=np.stack([extend(profiles(row)[0]) for row in future])
    ans=[]
    for j,name in enumerate(EVENTS):
        matches=cnt[:,j]
        known=matches>0
        usable=known&(f<n)
        # One column per way of contributing to the mass of later failures at the same slot.
        masks={'seen':known,'mixed':usable,'no_success':known&(f==n),
               'other_only':~known&(f>0),'clean':f==0,'any_added_M':plans['M']>1,'any_added_C':plans['C']>1,
               'more_in_C':plans['C']>plans['M'],'less_in_C':plans['C']<plans['M']}
        assert np.all(usable.astype(int)+masks['no_success']+masks['other_only']+masks['clean']==1)
        prior=np.stack([chances(n,f,matches,b) for b in DRAWS],axis=1)
        assert np.max(np.abs(prior[:,0,1]))<=1.e-12 and (np.diff(prior,axis=1)>=-1.e-12).all()
        assert np.all(prior[:,-1,:]<=np.stack([known,usable],axis=1)+1.e-12)
        def metrics(w):
            rows=np.stack([np.bincount(task,weights=x,minlength=5) for x in w])
            return rows.tolist()
        views={}
        for key,q in laws.items():
            w=cov[:,:,j]*q
            assert w.shape==(4,len(task))
            alltask=metrics(w)
            views[key]=dict(total=alltask,slots={k:metrics(w*v) for k,v in masks.items()},
                            limited=(w@prior.reshape(len(n),-1)).reshape(4,len(DRAWS),2).tolist())
            m=views[key]['slots']
            np.testing.assert_allclose(np.add.reduce([m[k] for k in ('mixed','no_success','other_only','clean')]),alltask)
            np.testing.assert_allclose(np.add(m['mixed'],m['no_success']),m['seen'])
        ans.append(dict(event=name,slots={k:np.bincount(task[v],minlength=5).tolist() for k,v in masks.items()},views=views))
    return ans


def compute(root):
    a,c,x=collect(root,80)
    b,d,y=collect(root,84)
    assert np.array_equal(c,d) and b['previous']==a['actor']
    old=x+y
    task=c%5
    assert old[:,1].sum()==35728420 and old[:,2].sum()==979615
    risk=checked(root/b['job']/'risk-128000.pt',b['risk'])['scores']
    assert fingerprint([risk])==b['scores']
    plans={key:allocation(task,old,WEIGHTS[key]) for key in ('M','C')}
    laws={}
    hashes={}
    for key,path,sha in [('M','dense97mildbag.json',OLD),('C','force105starts.json',FORCE)]:
        assert digest(Path(path))==sha
        entry=json.loads(Path(path).read_bytes())
        assert entry['copies']==plans[key].tolist()
        p,q=probability(task,risk.numpy(),plans[key])
        hashes[key]=fingerprint([torch.from_numpy(z) for z in (p,q)])
        assert hashes[key]==entry['table']
        laws[key]=q
    # The original catalog gives every slot one copy before normalizing the task distribution.
    p,_=probability(task,risk.numpy(),np.ones_like(old[:,1]))
    np.testing.assert_allclose(np.bincount(task,weights=p),.2)
    laws['uniform']=p
    fut=[load_future(root,k,c) for k in PINS]
    out=analyze(task,old,plans,laws,fut)
    return dict(history=HISTORY,future=PINS,hashes=hashes,slots=len(c),schedules=list(PINS),
                nmin=int(old[:,1].min()),nmax=int(old[:,1].max()),attempts=int(old[:,1].sum()),draws=DRAWS,
                short=[int((old[:,1]<k).sum()) for k in DRAWS],events=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(compute(Path(sys.argv[1])/'target20'/'search'),allow_nan=False,separators=(',',':')))
