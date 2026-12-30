"""Three Gram matrices and two symmetrized products. Never exports model coefficients or gradients."""
from pathlib import Path
import hashlib,json,sys
import torch
import numpy as np
from dense_gram import digest,locate_std,DIM,START,NETS

def scaler(model,expected):
    locate_std(model)
    s=torch.load(model,map_location='cpu',weights_only=False)
    opt=s['optimizer_state_dict']
    p=opt['param_groups'][0]
    assert p['betas']==(.9,.999) and p['eps']==1.e-8 and not p['amsgrad']
    v=[]
    params=[]
    for j,(k,x) in enumerate((k,x) for k,x in s['actor_state_dict'].items() if not k.startswith('obs_normalizer.')):
        w=opt['state'][p['params'][j]]
        at=int(w['step'])
        assert at==1680020 and (1.-p['betas'][1]**at)==1.
        assert w['exp_avg_sq'].shape==x.shape and x.dtype==torch.float
        params.append(x.reshape(-1))
        v.append(w['exp_avg_sq'].reshape(-1))
    param=torch.cat(params)
    assert hashlib.sha256(param.numpy().tobytes()).hexdigest()==expected
    v=torch.cat(v).double()
    assert len(params)==23 and v.shape==(DIM,) and v.min()>=0 and torch.isfinite(v).all()
    return (v.sqrt()+p['eps']).reciprocal()


def capture(x,y,scale):
    assert x.shape==y.shape and len(x.shape)==2 and x.shape[1]==len(scale)
    pairs={'y':y@y.T}
    for tag in ('raw','scaled'):
        w=-x if tag=='raw' else -x*scale
        pairs[tag]=w@w.T
        c=w@y.T
        pairs[tag+'_mixed']=(c+c.T)/2
    ix=torch.tril_indices(len(y),len(y))
    return {k:v[ix[0],ix[1]].tolist() for k,v in pairs.items()}


def run(gram,folder,model):
    source=json.loads(gram.read_bytes())
    rows=source['rows']
    tag=source['tag']
    arms=source['methods']
    assert arms in [list('PXS'),list('PRWC')] and len(rows)==96
    assert tag==folder.name and source['actor']==START and source['network']==NETS
    assert source['part']=='formal' and source['labels']==['sweep','first','update']
    key=rows[0]['cards'][0]['P']['parameter']
    assert all(c[m]['parameter']==key for r in rows for c in r['cards'] for m in arms)
    scale=scaler(model,key)
    n=len(rows)
    raw=torch.empty((2,len(arms),n,DIM),dtype=torch.double)
    stamp=[]
    for i,row in enumerate(rows):
        path=folder/('vector-'+str(row['index'])+'.pt')
        assert digest(path)==row['vector']
        a=torch.load(path,map_location='cpu',weights_only=True)
        assert a.shape==(3,len(arms),DIM) and a.dtype==torch.double
        raw[0,:,i].copy_(a[0])
        raw[1,:,i].copy_(a[2])
        stamp.append(row['index'])
    assert torch.isfinite(raw).all()
    out={}
    for j,m in enumerate(arms):
        d=capture(raw[0,j],raw[1,j],scale)
        d['order']=[row['order'][j] for row in rows]
        ix=np.tril_indices(n)
        for name,k in [('raw',0),('y',2)]:
            q=np.zeros((n,n))
            q[ix]=d[name]
            q+=np.tril(q,-1).T
            for z,r in zip(q,rows,strict=True):
                np.testing.assert_allclose(z.sum(),
                                           r['self'][k][j][j]+r['other'][k][j][j],atol=1e-13,rtol=1e-9)
            np.testing.assert_allclose(q.diagonal(),[r['self'][k][j][j] for r in rows],rtol=1e-10,atol=1e-16)
        out[m]=d
    return dict(source=digest(gram),index=stamp,actor=START,parameter=key,methods=arms,rows=out)


if __name__=='__main__':
    torch.set_num_threads(4)
    a,b,c,d=map(Path,sys.argv[1:])
    v=run(a,b,c)
    with d.open('x') as f:
        json.dump(v,f,allow_nan=False,separators=(',',':'),sort_keys=True)
        f.write('\n')
    print(digest(d))
