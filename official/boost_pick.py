"""One extra degree of freedom in training data only. Match the original three cells first."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from force_pick import digest,collect,allocation,labels,signature,probability,fingerprint,OLD,HISTORY,BANK,PARENT

DEEP='3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d'
CONTACT='07ade6267827f80fd615aac5395c9c9f5976374a311e66a8141304009806be1f'


def extra(task,h,c):
    n,f=h[:,1:3].T
    assert 0<=c<=2
    u=(n-f)*(f+c*h[:,4])
    d=u/np.maximum(1,n*(n-1))
    z=np.ones_like(n)
    target=np.zeros_like(d)
    for t in range(5):
        ix=np.flatnonzero(task==t)
        assert d[ix].sum()>0
        a=7*ix.size*d[ix]/d[ix].sum()
        b=a.astype(np.int64)
        k=int(7*ix.size-b.sum())
        assert 0<=k<ix.size
        z[ix]+=b
        z[ix[np.lexsort((ix,b-a))[:k]]]+=1
        target[ix]=.2*(1+a)/(8*ix.size)
    np.testing.assert_array_equal(np.bincount(task,z),8*np.bincount(task))
    assert z.min()>=1 and (z[d==0]==1).all()
    return z,target


def build(root):
    data=[]
    for name,sha in [('dense97mildbag',OLD),('force105starts',CONTACT),('dense97deepbag',DEEP)]:
        path=Path(name+'.json')
        assert digest(path)==sha
        data.append(json.loads(path.read_bytes()))
    a,s,x=collect(root,80)
    b,t,y=collect(root,84)
    assert a['actor']==b['previous'] and np.array_equal(s,t)
    assert b['actor']==PARENT and b['bank']==BANK
    task=t%5
    h=x+y
    kinds=labels(h)
    assert list(kinds.sum(0))==[38519,75351,406415,413762,45568]
    np.testing.assert_array_equal(kinds@[3,3,3,1,1],h[:,2]+2*h[:,4])
    dr,d0=extra(task,h,0)
    xr,d1=extra(task,h,2)
    m=[allocation(task,h,[1]*5),allocation(task,h,[3,3,3,1,1]),dr,xr]
    assert xr.sum()==2097152
    f=root/b['job']/'risk-128000.pt'
    assert digest(f)==b['risk']
    risk=torch.load(f,map_location='cpu',weights_only=True)['scores']
    assert fingerprint([risk])==b['scores']
    p,q=np.stack([probability(task,risk.numpy(),j) for j in m],axis=1)
    laws=[fingerprint([torch.from_numpy(i),torch.from_numpy(j)]) for i,j in zip(p,q,strict=True)]
    for i,r in enumerate(data):
        assert r['actor']==PARENT and r['bank']==BANK and r['scores']==b['scores']
        assert np.array_equal(m[i],r['copies']) and r['array']==signature(m[i]) and r['table']==laws[i]
    assert float((p/q).max())*4/3<2.8
    plan=digest(Path(__file__).with_name('BOOST_DATA_CN.md'))
    ratio=fingerprint([torch.from_numpy(p[-1]/q[-1]).float()])
    table=dict(data[-1],tag='boostbag',copies=xr.tolist(),array=signature(xr),table=laws[-1],
               ratio=ratio,certificate=plan)
    def change(v):
        low,high=v[1]-v[0],v[3]-v[2]
        return dict(tv1=float(np.abs(low).sum()/2),tv7=float(np.abs(high).sum()/2),
                    error_l1=float(np.abs(high-1.75*low).sum()))
    uniform=.2/np.bincount(task)[task]
    def small(weights):
        n,f=h[:,1:3].T
        d=(kinds@weights)*(n-f)/np.maximum(1,n*(n-1))
        from math import fsum
        sums=np.array([fsum(d[task==t]) for t in range(5)])
        return uniform*.5+.1*d/sums[task]
    small0=small([1]*5)
    small1=small([3,3,3,1,1])
    exact=change([small0,small1,d0,d1])
    assert exact['error_l1']<1e-14
    note=dict(order=['MR','CR','DR','XR'],arrays=[signature(j) for j in m],laws=laws,design=plan,
              moved=[int(abs(m[i+1]-m[i]).sum()//2) for i in (0,2)],ideal=exact,p=change(p),q=change(q),
              masses=[{'has_force_success':v[:,(h[:,4]>0)&(h[:,1]>h[:,2])].sum(1).tolist(),
                       'by_task':np.stack([np.bincount(task,w) for w in v]).tolist()} for v in [p,q]])
    return table,note


if __name__=='__main__':
    torch.set_num_threads(2)
    assert sys.argv[2] in ('starts','change')
    report=build(Path(sys.argv[1])/'target20'/'search')[int(sys.argv[2]=='change')]
    print(json.dumps(report,separators=(',',':'),allow_nan=False,sort_keys=True))
