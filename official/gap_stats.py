"""Separate changes across controls, repeats and translated worlds. All pair averages use fixed command/lane denominators."""
import json,sys
from pathlib import Path
import numpy as np
from gap_review import digest,parameters,value,ahead
REVIEW='3292ae8b6234f66dadf0d9f12f8b8bad822737159f7739ffd4ef6da36f911336'
CELLS='abcd'
KINDS=('varied','always','same_slot_success')


def compare(x,y):
    # x and y are one or more stacked comparisons. Percentiles pool differences over compared pairs.
    assert x.shape==y.shape and x.ndim==3 and x.shape[-1]==8
    a=x>50
    b=y>50
    n=len(x)
    delta=np.abs(x-y)
    on=(~a&b).sum()/n
    off=(a&~b).sum()/n
    assert on-off==(b.sum()-a.sum())/n
    return dict(on=on,off=off,flip=on+off,median=np.median(delta),p90=np.quantile(delta,.90),
                first=a.sum()/n,second=b.sum()/n,n=int(a.size//n),pairs=n)


def sweep(x):
    assert x.ndim==4 and x.shape[0]==2 and x.shape[-2:]==(10,8)
    assert np.isfinite(x).all() and (x>=0).all()
    y=x[:,:,3,:]
    z=y>50
    def mixed(v):
        s=(v>50).sum(-1)
        return ((s>0)&(s<8)).sum(-1)
    repeat=compare(y[:1],y[1:])
    grid=compare(y,x[:,:,8,:])
    native=compare(x[:,:,0,:],x[:,:,9,:])
    shifts=[compare(y,x[:,:,i,:]) for i in (4,5,6,7)]
    return dict(repeat=repeat,grid=grid,native=native,shifts=shifts,lanes=mixed(y),both=((z.sum(-1)>0)&(z.sum(-1)<8)).all(0).sum(),
                unaligned=mixed(x[:,:,0,:]))


def across(x,y):
    assert x.shape==y.shape and x.shape[0]==2
    return compare(np.repeat(x,2,0),np.concatenate((y,y),0))


def stats(data):
    a={k:sweep(data[k]) for k in CELLS}
    r={}
    for name in ['ab','ac','bd','cd','ad','bc']:
        before,after=name
        x,y=(data[k][:,:,3,:] for k in name)
        p=across(x,y)
        p['within']=(a[before]['repeat']['flip']+a[after]['repeat']['flip'])/2
        p['excess']=p['flip']-p['within']
        r[name]=p
    q={k:(data[k][:,:,3,:]>50).mean(0) for k in CELLS}
    h1=q['b']-q['a']
    h2=q['d']-q['c']
    f1=q['c']-q['a']
    f2=q['d']-q['b']
    h=.5*(h1+h2)
    f=.5*(f1+f2)
    total=q['d']-q['a']
    assert np.array_equal(h+f,total) and np.array_equal(h2-h1,f2-f1)
    for name,v in zip(['ab','cd','ac','bd','ad','bc'],[h1,h2,f1,f2,total,q['c']-q['b']],strict=True):
        assert v.sum()==r[name]['on']-r[name]['off']
    changes=dict(shorten=h.sum(),faster=f.sum(),interaction=(f2-f1).sum(),net=total.sum())
    # Count commands with a net increase, decrease or no change in the eight-lane total.
    def signs(u):
        t=u.sum(1)
        return dict(higher=(t>0).sum(),lower=(t<0).sum(),equal=(t==0).sum(),n=len(t))
    return dict(cells=a,comparisons=r,change=changes,
                commands=dict(shorten=signs(h),faster=signs(f),net=signs(total),interaction=signs(h2-h1)))


def build(root):
    f=root/'gap120formal.json'
    doc=json.loads(f.read_bytes())
    assert doc['phase']=='formal' and doc['checker']==REVIEW==digest(root/'gap_review.py')
    traces=doc['logs']
    groups={}
    for kind,n in zip(KINDS,[26,9,29],strict=True):
        data={}
        for k in CELLS:
            z=[]
            for rep in '12':
                v=traces[k+rep]
                r=v['proof']
                assert parameters(k)==(r['substeps'],r['period']) and r['horizon']==ahead(k)
                rows=[row for row in v['rows'] if row['kind']==kind]
                x=np.asarray([row['force'] for row in rows])
                assert x.shape==(n,10,8) and np.array_equal(x>50,(np.array([row['code'] for row in rows])&2)!=0)
                assert np.array_equal((x>50).sum((0,2)),v['groups'][kind]['forces'])
                z.append(x)
            data[k]=np.stack(z)
        groups[kind]=stats(data)
    return value(dict(source=digest(f),reader=digest(Path(__file__)),groups=groups))


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),sort_keys=True,indent=1,allow_nan=False))
