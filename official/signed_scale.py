"""Read only. Extract the signed eight sigma coordinates from paired frozen-policy replays."""
from pathlib import Path
import hashlib,sys,json,io
import numpy as np


def digest(x):
    return hashlib.sha256(x).hexdigest()


def inception(source):
    import torch
    raw=source.read_bytes()
    assert digest(raw)=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    obj=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    assert obj['iter']==84000
    pars=[(k,v) for k,v in obj['actor_state_dict'].items() if not k.startswith('obs_normalizer.')]
    opt=obj['optimizer_state_dict']
    grp,=opt['param_groups']
    order=grp['params']
    assert sum(v.numel() for k,v in pars)==1749136 and len(order)>=len(pars)
    assert all(opt['state'][i]['exp_avg'].shape==opt['state'][i]['exp_avg_sq'].shape==v.shape
               for (_,v),i in zip(pars,order))
    j,=[i for i,(k,v) in enumerate(pars) if k=='distribution.std_param']
    sigma=pars[j][1].double().numpy()
    offset=sum(v.numel() for k,v in pars[:j])
    st=opt['state'][order[j]]
    assert offset==622976 and sigma.shape==(8,) and np.all(sigma>0) and int(st['step'])==1680020
    return dict(model=digest(raw),offset=offset,std=sigma.tolist(),lr=grp['lr'],
                first=st['exp_avg'].tolist(),second=st['exp_avg_sq'].tolist())


def schema(stage):
    if stage=='pick':
        return 'pickGram116formal.json','Pick116Formala',1161000,'PRWC',('W-R','W-P','W-C','C-R')
    assert stage=='piece'
    return 'pieceGram118formal.json','Part118Formala',1185000,'RWES',('W-R','E-R','S-R','E-W','S-W','S-E')


def collect(root,jobs,stage,pin):
    import torch
    file,tag,start,arms,_=schema(stage)
    raw=Path(file).read_bytes()
    assert digest(raw)==pin
    d=json.loads(raw)
    assert d['tag']==tag and d['part']=='formal' and d['methods']==list(arms)
    assert d['labels']==['sweep','first','update'] and d['size']==1749136
    assert d['network']=='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a'
    checkpoint,=(jobs/'SearchGrowplainS78U4000/logs/rsl_rl/nist').glob('*/model_84000.pt')
    init=inception(checkpoint)
    off=init['offset']
    assert d['offset']==off and d['actor']==init['model']
    assert len(d['rows'])==len({r['vector'] for r in d['rows']})==96
    out=[]
    peak=0.
    for i,row in enumerate(d['rows'],start):
        assert row['index']==i
        data=(root/'target20/search'/tag/f'vector-{i}.pt').read_bytes()
        assert digest(data)==row['vector']
        t=torch.load(io.BytesIO(data),weights_only=True,map_location='cpu')
        assert t.dtype==torch.float64 and t.shape==(3,4,d['size'])
        err=float((t@t.transpose(-1,-2)-torch.tensor(row['self'],dtype=t.dtype)).abs().max())
        assert err<1.e-9
        peak=max(peak,err)
        # Both losses contain entropy. Updates are final minus initial, averaged over two reshuffles.
        out.append(dict(index=i,hash=row['vector'],coords=t[...,off:off+8].tolist()))
        del t,data
    return dict(stage=stage,program=digest(Path(__file__).read_bytes()),source=digest(raw),init=init,
                methods=list(arms),channels=d['labels'],peak=peak,rows=out)


def estimates(z,seed,draws=10000):
    assert z.ndim==2 and z.shape[0]==96 and np.isfinite(z).all()
    n,m=z.shape
    mean=z.mean(0)
    a=(z-mean)/np.sqrt(n*(n-1))
    se=np.linalg.norm(a,axis=0)
    live=se>0
    rng=np.random.default_rng(seed)
    mx=np.concatenate([np.abs(rng.standard_normal((200,n))@(a[:,live]/se[live])).max(1)
                       for _ in range(draws//200)])
    assert len(mx)==draws and np.isfinite(mx).all()
    c=float(np.quantile(mx,.95))
    return np.stack((mean,se,mean-c*se,mean+c*se,(z<0).sum(0)),1),c


def stats(d):
    stage=d['stage']
    _,_,start,arms,diffs=schema(stage)
    assert list(arms)==d['methods'] and d['channels']==['sweep','first','update']
    assert [v['index'] for v in d['rows']]==list(range(start,start+96))
    a=np.asarray([x['coords'] for x in d['rows']])
    assert a.shape==(96,3,4,8)
    a[:,:2]*=-1 # negative loss gradient: positive means increasing sigma
    u={m:a[:,:,i,:] for i,m in enumerate(arms)}
    for key in diffs:
        i,j=key.split('-')
        u[key]=u[i]-u[j]
    keys=list(u)
    mat=np.stack(list(u.values()),axis=1).reshape(96,-1)
    seed=118408+int(stage=='piece')
    data,c=estimates(mat,seed)
    result={k:dict(zip(d['channels'],x.tolist(),strict=True))
            for k,x in zip(keys,data.reshape(len(keys),3,8,5),strict=True)}
    return dict(seed=seed,draws=10000,critical=c,family=mat.shape[1],
                columns=['mean','se','lower','upper','negative'],effects=result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    record=collect(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
    record['results']=stats(record)
    print(json.dumps(record,sort_keys=True,allow_nan=False,separators=(',',':')))
