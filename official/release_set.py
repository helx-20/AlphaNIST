"""Screen the 24-step no-policy panels for early drops. Keep training mask separate."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from release_path import drop,setup,BASE,MODES,ARMS,value,digest,SEEDS,TAGS,TASKS

EPS=.02
N=262144


def single(q):
    X=q['x']
    i=q['b']
    n=q['n']
    y=q['flags']
    assert X.shape==(n.sum(),21) and np.all((n>=1)&(n<=24))
    assert np.array_equal(X[i+n-1,7]>50.,y[:,2])
    assert np.array_equal(i,n.cumsum()-n)
    assert y.shape==(len(n),6) and not y[:,[0,5]].any()
    p=q['p'][:,10:13].astype(float)
    y0=X[np.column_stack((i,i+np.minimum(n-1,1))),12:15]
    disp=(p[:,None]-y0)*1000
    err=np.abs(disp[:,:,2]-drop([1,2])).max(1)
    xy=np.linalg.norm(disp[:,:,:2],axis=2).max(1)
    b=(n>=2)&(xy<=EPS)&(err<=EPS)
    return np.stack((b,y[:,2],y[:,3],n),axis=1)


def masks(z):
    assert z.ndim==3 and z.shape[1:]==(4,4)
    free,force,out,steps=np.moveaxis(z,2,0)
    has=(steps>=2).all(1)
    settle=free.all(1)
    assert not (settle&~has).any()
    impact=force.all(1)
    edge=out.all(1)
    same=(steps==steps[:,:1]).all(1)
    return dict(total=np.ones(len(z),bool),too_short=~has,not_drop=has&~settle,
        drop=settle,force=settle&impact,other=settle&~impact,oob=settle&edge,
        force_only=settle&impact&~edge,edge_only=settle&edge&~impact,
        either=settle&(impact|edge),overlap=settle&impact&edge,neither=settle&~impact&~edge,
        exact=settle&impact&same,hand_away=settle&force[:,1].astype(bool)&force[:,3].astype(bool),
        any_force=settle&force.any(1),non_drop_force=~settle&impact,non_drop_edge=~settle&edge)


def gather(data,k):
    paths=[]
    for m in MODES:
        batch=[z for z in data if z[0]==k and z[3]==m]
        assert [z[2] for z in batch]==list(range(8 if k else 107))
        for ix in range(2):
            tape=np.concatenate([single(x[6][ix])[x[5]] for x in batch])
            key=np.concatenate([x[4][x[5]] for x in batch])
            if k==0:
                arg=key.argsort()
                key,tape=key[arg],tape[arg]
                assert np.array_equal(key,np.arange(N))
            if paths:
                assert np.array_equal(key,slots)
            slots=key
            paths.append(tape)
    assert len(paths)==4 and MODES==('open','close') and ARMS==('saved','raised')
    return slots,np.stack(paths,1)


def summary(z,c,sid,old=None,n=None):
    m=masks(z)
    assert len(c)==len(sid)==len(z)
    info={}
    fail=np.zeros(len(c),int)
    if old is not None:
        assert n.shape==old.shape==fail.shape
        fail[old!=0]=np.arange(1,np.count_nonzero(old)+1)
    for k,u in m.items():
        assert u.dtype==bool
        item=dict(n=u.sum(),slots=np.unique(sid[u]).size,tasks=np.bincount(c[u]%5,minlength=5),
                  tags=np.bincount(c[u]//5,minlength=7),
                  cells=np.bincount(c[u],minlength=35).reshape(7,5))
        if old is not None:
            ok=old==0
            ok_ids=np.unique(sid[ok])
            item.update(out=np.bincount(old[u],minlength=5),
                cell_fail=np.bincount(c[u&~ok],minlength=35).reshape(7,5),
                wins_elsewhere=(~ok[u]&np.isin(sid[u],ok_ids)).sum())
            if k in ('force','oob','either','hand_away'):
                item.update(fail_ids=fail[u&~ok].tolist(),
                   old_force_same=np.sum(u&(old==1)&np.all(n[:,None]==z[:,:,3],axis=1)),
                   old_oob_same=np.sum(u&(old==2)&np.all(n[:,None]==z[:,:,3],axis=1)))
        info[k]=item
    for v in ('n','tasks','tags','cells')+(() if old is None else ('out','cell_fail')):
        def check(lhs,*rhs):
            np.testing.assert_array_equal(info[lhs][v],sum(info[r][v] for r in rhs))
        check('total','too_short','not_drop','drop')
        check('drop','force','other')
        check('drop','either','neither')
        check('either','force_only','edge_only','overlap')
    return info


def run(root,lab,src,dest):
    data,evaldata,ge,board=setup(root,lab,src)
    details=[]
    stores=[]
    for k,seed in enumerate((0,*SEEDS)):
        f=(root/'fiveBanks'/str(seed)/'bank.pt' if k else root/'target20/pool62/shared.pt')
        d=torch.load(f,weights_only=True,map_location='cpu')
        assert not d['state'][:,66:72].count_nonzero()
        slots,trace=gather(data,k)
        cells=d['cells'].numpy()[slots]
        if k:
            assert np.array_equal(slots,evaldata['slot'][k-1].ravel())
            assert np.array_equal(cells//5,evaldata['tag'][k-1].ravel())
            details.append((trace,cells,slots+(k-1)*8192))
        else:
            assert len(slots)==N
            train=summary(trace,cells,slots)
            m=masks(trace)
            b=(m['drop'].astype(np.uint8)*4+m['force']*2+m['oob']).astype(np.uint8)
            assert set(np.unique(b))<={0,4,5,6,7}
            raw=b.tobytes()
        stores.append(digest(f))
    z,c,sid=[np.concatenate(q) for q in zip(*details,strict=True)]
    old=evaldata['a'][...,6].ravel()
    n=evaldata['n'][...,6].ravel()
    assert len(old)==len(z)==102400 and np.count_nonzero(old)==396
    ev=summary(z,c,sid,old,n)
    if dest.exists():
        assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as f:
            f.write(raw)
    return value(dict(catalog=stores,train=train,evaluation=ev,mask=hashlib.sha256(raw).hexdigest(),
                      motion=digest(BASE/'caseMotion119.json'),mm=EPS,steps=2,arms=ARMS,modes=MODES,tags=TAGS,tasks=TASKS))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),separators=(',',':'),sort_keys=True,allow_nan=False))
