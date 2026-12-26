"""Recover signed forecasts and actual first endpoints on the original periodic training snapshots.
CPU only. Never invert p*(1-p) to guess which side of 1/2 was meant.
"""
from pathlib import Path
import json,sys
import numpy as np
from action_train_end import W,ARMS,MARGIN,FIELDS,digest,endpoints,verify

STATUS=('closed','success_open','failure_open','open')
TERMS=('pairs','flips','aligned','opposed','tied','sum_abs_x','xx','xy','xx_same','sse','prefix_rows')


def schedule(n):
    assert n in (36,4000)
    times=[32,512] if n==36 else list(range(3200,32*n,3200))
    assert all(0<k<=32*n-MARGIN and k%32==0 for k in times)
    return times


def metrics(x,y,rows):
    assert x.shape==y.shape==rows.shape and x.ndim==1
    assert (np.abs(x)<=1.).all() and np.isin(y,[-1,0,1]).all()
    assert np.all((2<=rows)&(rows<=16))
    xy=x*y
    same=y==0
    return [len(x),int((~same).sum()),int((xy>0).sum()),int((xy<0).sum()),int(((xy==0)&~same).sum()),
            float(np.abs(x).sum()),float(x@x),float(x@y),float(x[same]@x[same]),float((x-y)@(x-y)),int(rows.sum())]


def signals(left,a,b,s,d,p,q):
    """s,d are natural clean success indicators. p,q are the two remaining success forecasts."""
    assert left in (8,16,24,32) and len(s)==len(a)==len(b)==len(d)==len(p)==len(q)
    assert s.dtype==d.dtype==np.bool_ and p.dtype==q.dtype==np.float32
    assert (a>0).all() and (b>0).all() and np.all((0<=p)&(p<=1)&(0<=q)&(q<=1))
    u,v=a<=left,b<=left
    pred=np.where(u,s.astype(np.float32),p)-np.where(v,d.astype(np.float32),q)
    x=pred.astype(np.float64)
    y=s.astype(np.float64)-d.astype(np.float64)
    won=(s&u)|(d&v)
    kind=np.where(u&v,0,np.where(u|v,np.where(won,1,2),3))
    assert np.array_equal(x[kind==0],y[kind==0])
    assert np.all((x*y)[kind<3]>=0)
    return kind,x,y


def inspect(left,a,b,s,d,p,q,record,bonus):
    kind,x,y=signals(left,a,b,s,d,p,q)
    l,r=np.minimum(8,a),np.minimum(8,b)
    rows=l+r
    assert record.shape==(len(FIELDS),) and np.isfinite(record).all()
    counts=[len(x),(kind==0).sum(),np.isin(kind,[1,2]).sum(),(kind==3).sum(),
            np.sum((y!=0)&(kind==0)),l.sum(),r.sum()]
    assert np.array_equal(counts,record[:7])
    k=4. if bonus else 0.
    orig=record[[7,8,9,12]]
    have=np.array([np.abs(x).sum(),x@x,k*(np.abs(x)@rows),k*k*((x*x)@rows)])
    np.testing.assert_allclose(orig,have,rtol=3.e-6,atol=1.e-10)
    return kind,x,y,rows


def forecast(panel,scores):
    p=panel['p'].numpy()
    assert p.shape==(W,) and p.dtype==np.float64 and np.all((p>=0)&(p<=1))
    np.testing.assert_allclose(1.+p*(1.-p),scores.numpy(),rtol=0.,atol=5.e-16)
    return np.float32(1.)-p.astype(np.float32)


def rank(path,r,c,tag,n):
    import torch
    seed=r['seed']
    assert seed==c['seed']
    def take(key,sha):
        src=path/f'{key}-{seed}.pt'
        assert digest(src)==sha
        return torch.load(src,map_location='cpu',weights_only=True)
    rec=take('action',c['record'])['contrast']
    assert rec['tag']==tag and rec['bonus']==(tag in ARMS[2:]) and tuple(rec['columns'])==FIELDS
    assert rec['beta']==4 and rec['shared']==(tag in ARMS[1::2])
    z=rec['rows'].numpy()
    assert z.shape==(n,4,len(FIELDS)) and z[:,:,0].sum()==c['count']
    tape=take('pool',r['tape'])
    assert tape['seed']==seed
    cells=tape['panels']
    ticks=schedule(n)
    us={k:forecast(cells[k],tape['scores'][k//8-1]) for k in set(ticks+[32,512])}
    checked=[]
    for snap in rec['examples']:
        k=(int(snap['block'])+1)*32
        if k in us:
            assert np.array_equal(us[k],snap['u'].numpy())
            checked.append(k)
    assert checked==([32,512] if n==36 else [32,512,64000])
    moves=tape['moves'].numpy()
    assert len(moves)==c['count']
    del cells,tape,rec
    tree=take('tree',r['record'])
    at,slots=tree['draw_summary']['resets'].numpy().astype(np.int64).T
    tasks=tree['slots']['cells'].numpy()%5
    del tree
    fail=take('coverage-tree',r['coverage'])['rows'].numpy()
    t,a,b,sa,sb,_=endpoints(at,moves,fail,32*n,slots,tasks)
    del at,slots,fail
    out=[]
    for k in ticks:
        group=[]
        for j in range(4):
            tick=k-32+j*8
            start,end=np.searchsorted(t,[tick,tick+1])
            w=slice(start,end)
            assert (sa[w]>=0).all() and (sb[w]>=0).all()
            p,q=us[k][moves[w,1:3]].T
            row=z[k//32-1,j]
            group.append(inspect(k-tick,a[w],b[w],sa[w]==0,sb[w]==0,p,q,row,tag in ARMS[2:]))
        kind,x,y,rows=map(np.concatenate,zip(*group,strict=True))
        out.append([metrics(x[kind==v],y[kind==v],rows[kind==v]) for v in range(4)])
        assert sum(m[0] for m in out[-1])==z[k//32-1,:,0].sum()
    return dict(seed=seed,checked=checked,rows=out)


def run(root,first,n):
    import torch
    torch.set_num_threads(2)
    result={}
    for tag in ARMS:
        name=f'Renew{tag.capitalize()}S{first}U{n}'
        f=Path(name+'.json')
        r=json.loads(f.read_bytes())
        verify(r,tag,first,n)
        assert f.with_suffix('.out').read_text().splitlines()[-1]=='DONE'
        assert digest(f.with_suffix('.log'))==r['log']
        folder=root/'target20'/'search'/name
        data=[rank(folder,v,p,tag,n) for v,p in zip(r['ranks'],r['pairing'],strict=True)]
        result[tag]=dict(proof=digest(f),model=r['model']['sha'],ranks=data)
    return dict(code=digest(Path(__file__)),base=digest(Path(__file__).with_name('action_train_end.py')),
                first=first,updates=n,status=STATUS,terms=TERMS,ticks=schedule(n),groups=result)


if __name__=='__main__':
    assert len(sys.argv)==4
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),allow_nan=False,separators=(',',':')))
