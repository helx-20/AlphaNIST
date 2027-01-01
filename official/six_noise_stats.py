"""Signed changes relative to the uniform segment draw, stratified by training archive."""
import sys,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from six_stats import read,ARMS

COLUMNS=('selection','mass','mean','scale','initial','move')
SEED=971925


def vector(r,sd):
    parts=[]
    for p in r['pools']:
        y=p['noise']
        z=np.asarray([y['arms'][k] for k in ARMS],float)
        assert z.shape==(6,5,8) and np.array_equal(sd,y['sd'])
        np.testing.assert_allclose(z[:,:4].sum(1)+y['full'],z[:,4],atol=1.e-12,rtol=1.e-10)
        parts.append(z)
    u=np.mean(parts,axis=0)
    g=np.array(r['noise']['grad'])
    v=np.array(r['noise']['move'])
    assert g.shape==v.shape==(6,8)
    err=np.max(np.abs(u[:,4]-g))
    assert err<3.e-6 and abs(err-r['noise']['gap'])<1.e-13
    return np.concatenate([u[:,:4],g[:,None],v[:,None]],1)


def analyze(groups,boots=10000):
    sd=groups[0][0]['pools'][0]['noise']['sd']
    assert len(sd)==8 and min(sd)>0 and len(groups)==4
    x=np.array([[vector(r,sd) for r in group] for group in groups])
    h,n=x.shape[:2]
    assert n>=4 and x.shape==(h,n,6,6,8) and np.isfinite(x).all()
    delta=x[:,:,1:]-x[:,:,:1]
    residual=float(np.max(np.abs(delta[:,:,:,:4].sum(3)-delta[:,:,:,4])))
    assert residual<6.e-6
    y=delta.reshape(h,n,-1)
    labels=[m+'_'+str(j+1)+'_'+key for m in ARMS[1:] for key in COLUMNS for j in range(8)]
    assert y.shape[-1]==len(set(labels))==240
    obs=y.mean((0,1))
    d=(y-y.mean(1,keepdims=True)).reshape(h*n,-1)/h/np.sqrt(n*(n-1))
    s=np.linalg.norm(d,axis=0)
    keep=s>0
    rng=np.random.default_rng(SEED)
    crit=float(np.quantile(np.abs(rng.normal(size=(boots,h*n))@(d[:,keep]/s[keep])).max(1),.95))
    items={}
    missing=[]
    for k,v,u in zip(labels,obs,s,strict=True):
        if u==0:
            missing.append(k)
        else:
            items[k]=dict(point=float(v),se=float(u),lo=float(v-u*crit),hi=float(v+u*crit))
    signs={}
    for m in ARMS[1:]:
        for j in range(1,9):
            p=m+'_'+str(j)
            a=items.get(p+'_initial')
            b=items.get(p+'_move')
            z=0
            if a and b:
                if max(a['hi'],b['hi'])<0:
                    z=-1
                if min(a['lo'],b['lo'])>0:
                    z=1
            signs[p]=z
    baseline=x.mean((0,1))
    return dict(h=h,n=n,std=sd,seed=SEED,boots=boots,family=len(labels),missing=missing,critical=crit,
                absolute={k:dict(initial=rec[4].tolist(),move=rec[5].tolist()) for k,rec in zip(ARMS,baseline,strict=True)},
                items=items,direction=signs,closure=residual,peak=max(r['noise']['gap'] for g in groups for r in g))


def check(folder):
    path=folder/'sixResults97.json'
    raw=path.read_bytes()
    d=json.loads(raw)
    files=[folder/k['file'] for k in d['sources']]
    source,groups=read(files)
    assert d['sources']==source and d['strata']==4 and d['per']==48
    return dict(**analyze(groups),source=sha256(raw).hexdigest())


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
