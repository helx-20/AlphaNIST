"""How well do early versus late historical contact failures predict the next training windows?"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from force_pick import collect,allocation,labels,signature,probability,fingerprint,digest,CELL_SHA,HISTORY,BANK,OLD
from fresh_read import receipts,checked

PINS={
    88:'b1646cf7bb4a9818c729067b4ccab0eed4a87a998f870ec09de8dac4b234a095',
    92:'25c8d626cd0e35efffe3c2b8bba6a38a0d48012e393ec5bea1bad49a6e1d3bdc',
    96:'1988596de7cf0f2283e2db22b255b93b50ab9348187215bd044b58b4e13f4ce9',
    100:'f3db26e5cf9bba2e112cdf00dcdf05f58c30169c2c223a53ab5441c33f4def40',
}
FORCE='07ade6267827f80fd615aac5395c9c9f5976374a311e66a8141304009806be1f'
WEIGHTS={'M':[1]*5,'C':[3,3,3,1,1],'first':[3,1,1,1,1],'two_five':[1,3,1,1,1],'later':[1,1,3,1,1]}
FIELDS=['steps','completed','failed','safety','contact','contact_on_first','contact_in_five','failed_in_five']
OUTCOMES=('first','two_five','later','other_safety','timeout')


def profiles(x):
    n=x[:,1]
    assert n.min()>1 and labels(x).shape==(len(n),5)
    rate=labels(x)/n[:,None]
    mix=rate*((n-x[:,2])/(n-1))[:,None]
    assert np.allclose(rate.sum(1),x[:,2]/n) and (rate>=0).all()
    assert (mix>=0).all() and np.all(mix<=rate)
    return rate,mix


def cross(before,after,q):
    """Use the conditional distribution given contact failure in both windows."""
    assert before.shape==after.shape==(len(q),3)
    assert q.ndim==1 and (q>0).all()
    pair=(before*q[:,None]).T@after
    denom=pair.sum()
    np.testing.assert_allclose(denom,q@(before.sum(1)*after.sum(1)))
    if denom==0:
        return dict(mass=0.,table=pair.tolist(),same=None,independent=None,by_row=[None]*3)
    joint=pair/denom
    row,col=joint.sum(1),joint.sum(0)
    match=float(np.trace(joint))
    ref=float(row@col)
    by=[None if not r else [float(joint[j,j]/r),float(col[j])] for j,r in enumerate(row)]
    assert abs(sum(row[j]*(b[0]-b[1]) for j,b in enumerate(by) if b is not None)-(match-ref))<1e-12
    return dict(mass=float(denom),table=pair.tolist(),same=match,independent=ref,by_row=by)


def table(task,old,new,laws):
    u,_=profiles(old)
    z,m=profiles(new)
    n=new[:,1]
    result={}
    for name,(p,q) in laws.items():
        ends=[]
        for k in range(5):
            keep=task==k
            t=q[keep]
            entry=dict(task=k,mass=float(t.sum()),target=float(p[keep].sum()),
                       frequencies=(t@z[keep]).tolist(),mixed=(t@m[keep]).tolist(),
                       occurrence=float(t@((new[keep,2]<n[keep])&(new[keep,4]>0))))
            if name in ('P','M','C'):
                entry['cross']=cross(u[keep,:3],z[keep,:3],t)
            ends.append(entry)
        np.testing.assert_allclose([r['target'] for r in ends],.2)
        np.testing.assert_allclose(np.sum([r['frequencies'] for r in ends],0),q@z)
        np.testing.assert_allclose(np.sum([r['mixed'] for r in ends],0),q@m)
        result[name]=ends
    return dict(laws=result,completed=int(n.sum()),events=labels(new).sum(0).tolist(),
                minimum=int(n.min()),zero_mass=0.)


def load_future(root,k,cells):
    d,h=receipts(k,'P')
    assert h[d['stem']+'.json']==PINS[k]
    v=0
    for r in d['ranks']:
        obj=checked(root/d['stem']/('control-%d.pt'%r['seed']),r['record'])
        assert obj['bank']==BANK and obj['seed']==r['seed'] and obj['ticks']==128000
        s=obj['slots']
        assert list(s['fields'])==FIELDS and signature(s['cells'].numpy())==CELL_SHA
        assert np.array_equal(s['cells'].numpy(),cells)
        a=s['counts'].numpy()
        assert a.shape==(3,262144,8) and not a[[0,2]].any() and a.min()>=0
        assert a[1,:,1].sum()==r['completed']
        v=v+a[1].astype(np.int64)
    return v


def run(root):
    a,c,x=collect(root,80)
    b,d,y=collect(root,84)
    assert np.array_equal(c,d) and b['previous']==a['actor']
    old=x+y
    task=c%5
    assert old[:,1].sum()==35728420 and old[:,2].sum()==979615
    f=root/b['job']/'risk-128000.pt'
    risk=checked(f,b['risk'])['scores']
    assert fingerprint([risk])==b['scores']
    plans={'P':np.ones_like(old[:,1]),**{name:allocation(task,old,z) for name,z in WEIGHTS.items()}}
    laws={name:probability(task,risk.numpy(),v) for name,v in plans.items()}
    for name,path,sha in [('M','dense97mildbag.json',OLD),('C','force105starts.json',FORCE)]:
        assert digest(Path(path))==sha
        r=json.loads(Path(path).read_bytes())
        assert r['copies']==plans[name].tolist()
        assert r['table']==fingerprint([torch.from_numpy(z) for z in laws[name]])
    summaries={name:dict(copies=signature(plans[name]),moved=int(abs(plans[name]-plans['M']).sum()//2),
                         table=fingerprint([torch.from_numpy(z) for z in law])) for name,law in laws.items()}
    samples={k:table(task,old,load_future(root,k,c),laws) for k in PINS}
    return dict(history=HISTORY,future=PINS,scores=b['scores'],weights=WEIGHTS,labels=OUTCOMES,
                tables=summaries,windows=samples)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])/'target20'/'search'),allow_nan=False,indent=2))
