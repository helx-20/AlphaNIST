"""Join passive 24-step traces by lane to the evaluation case list; save a separate training-only mask."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import torch
from case_motion_check import verify,MODES,ARMS,STEPS,STREAMS,LANES,digest
from case_original import collect,SEEDS
from case_card import value

N=262144
HERE=Path(__file__).resolve().parent


def boundary(p):
    lo=(p<np.array([0.,-.675,-.05],np.float32))
    hi=(p>np.array([1.,.675,1.],np.float32))
    return np.concatenate((lo,hi),axis=-1)


def extract(q,slot,use):
    p=q['p'][:,10:13]
    x=q['x']
    b=q['b']
    u=x[q['e'],12:15]
    flag=q['flags'][:,3]
    border=boundary(u)
    np.testing.assert_array_equal(flag,border.any(1))
    return {k:v[use] for k,v in dict(slot=slot,n=q['n'],all_flags=q['flags'],oob=flag,
            outside=boundary(p).any(1),side=border,pos=p,last=u,first=x[b,12:15],
            lowgrip=np.minimum.reduceat(np.linalg.norm(x[:,8:11],axis=1),b),
            high=np.maximum.reduceat(x[:,7],b)).items()}


def merged(data,k):
    pack=[]
    for m in MODES:
        raw=[r for r in data if r[0]==k and r[3]==m]
        assert [r[2] for r in raw]==list(range(8 if k else 107))
        for a in range(len(ARMS)):
            pieces=[extract(r[6][a],r[4],r[5]) for r in raw]
            arr={key:np.concatenate([q[key] for q in pieces]) for key in pieces[0]}
            if k==0:
                idx=arr['slot'].argsort()
                arr={key:v[idx] for key,v in arr.items()}
                np.testing.assert_array_equal(arr['slot'],np.arange(N))
            if pack:
                for key in ('slot','pos','outside'):
                    np.testing.assert_array_equal(arr[key],pack[0][key])
            pack.append(arr)
    return {key:np.stack([q[key] for q in pack],1) for key in pack[0]}


def population(z):
    oo=z['oob']
    side=z['side']
    code=np.packbits(oo.astype(np.uint8),axis=1,bitorder='little')[:,0]
    assert np.array_equal(code,oo@np.array([1,2,4,8]))
    return dict(count=int(len(oo)),oob=oo.sum(0),side=side.sum(0),flags=z['all_flags'].sum(0),
                initial=z['outside'].sum(0),bins=np.bincount(code,minlength=16)),code


def training(root,data,cert,folder):
    z=merged(data,0)
    f=root/'target20'/'pool62'/'shared.pt'
    assert digest(f)==cert['banks'][0]
    b=torch.load(f,weights_only=True,map_location='cpu')
    s=b['state'].numpy()
    c=b['cells'].numpy()
    np.testing.assert_allclose(s[:,59:62],z['pos'][:,0],atol=2.e-5,rtol=0.)
    pat,code=population(z)
    by=[]
    for i in range(5):
        by.append(population({k:v[c%5==i] for k,v in z.items()})[0])
    raw=code.tobytes()
    assert len(raw)==N and code.max()<16
    if folder.exists():
        assert folder.read_bytes()==raw
    else:
        with folder.open('xb') as out:
            out.write(raw)
    return dict(total=pat,tasks=by,mask=hashlib.sha256(raw).hexdigest())


def describe(z,idx):
    stats,_=population({k:v[idx] for k,v in z.items()})
    trace=[]
    for i in range(4):
        ff=z['first'][idx,i]*1000
        end=z['last'][idx,i]*1000
        n=z['n'][idx,i]
        low=z['lowgrip'][idx,i]*1000
        trace.append(dict(n=[n.min(),n.max()],near=[low.min(),low.max()],
                          xyz=[end.min(0),end.max(0)],first=[ff.min(0),ff.max(0)]))
    return dict(stats=stats,trace=trace)


def evaluation(root,data,cert):
    old,proof=collect(root)
    pieces=[]
    for j,seed in enumerate(SEEDS):
        assert cert['banks'][j+1]==digest(root/'fiveBanks'/str(seed)/'bank.pt')
        z=merged(data,j+1)
        np.testing.assert_array_equal(z['slot'][:,0],old['slot'][j].ravel())
        pieces.append(z)
    z={key:np.concatenate([q[key] for q in pieces]) for key in pieces[0]}
    p=z['pos'][:,0]
    g=old['slotid'].ravel()
    a=old['a'].reshape(-1,14)
    n=old['n'].reshape(-1,14)
    missing=np.unique(g[~np.isin(g,np.unique(g[(a==0).any(1)]))])
    assert len(missing)==13
    fail=(a[:,6]==2)
    early=fail&(n[:,6]<=STEPS)
    nums=(a[:,6]>0).cumsum()
    assert fail.sum()==42
    hist=json.loads((HERE/'caseHistory119.json').read_bytes())
    assert proof==hist['prior']
    rows={}
    for h,u in enumerate(missing):
        ok=g==u
        r=hist['rows'][h]
        assert r['id']==h+1 and r['bank']==u//8192+1 and r['attempts']==ok.sum()
        if not fail[ok].any() and r['id']!=12:
            continue
        s=torch.load(root/'fiveBanks'/str(SEEDS[r['bank']-1])/'bank.pt',weights_only=True,map_location='cpu')
        state=s['state'][u%8192].numpy()
        assert not state[66:72].any()
        np.testing.assert_allclose(p[ok]-state[None,59:62],0,atol=2.e-5,rtol=0.)
        rows['R%02d'%r['id']]=dict(**describe(z,ok),held=state[59:62]*1000,
                   task=r['task'],tag=r['tag'],length=n[ok,6],examples=nums[ok])
    return dict(proof=proof,total=population(z)[0],orig_oob=population({k:v[fail] for k,v in z.items()})[0],
                early=population({k:v[early] for k,v in z.items()})[0],rows=rows)


def run(root,lab,ver,mask):
    data,cert=verify(root,lab,'formal',ver)
    return value(dict(proof=cert,steps=STEPS,labels=[(m,r) for m in MODES for r in ARMS],
                 training=training(root,data,cert,mask),evaluation=evaluation(root,data,cert)))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4])),
                     allow_nan=False,sort_keys=True))
