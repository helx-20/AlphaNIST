"""Compare response of averaged parameters. Inference is over independent pools only."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

PAIR={115:['XP','SP','XS'],116:['WR','CR','WP','CP','RP','CW']}
PANEL='6b3987c144d5f52cfc26a7a25e72d553a7408d441b7c8fe8c8b35ce77aa6a931'


def moment(t):
    z=np.asarray(t['own'])
    p=np.asarray(t['other'])
    n,k,l=z.shape
    assert n>3 and k==l and z.shape==p.shape and np.isfinite(z).all() and np.isfinite(p).all()
    np.testing.assert_allclose(z,z.transpose(0,2,1),rtol=1.e-10,atol=1.e-12)
    np.testing.assert_allclose(p.sum(0),p.sum(0).T,rtol=1.e-10,atol=1.e-12)
    s=z.sum(0)
    u=p.sum(0)
    h=np.r_[s[None]/n,(s-z)/(n-1)]
    m=np.r_[u[None]/(n*(n-1)),(u-p-p.transpose(0,2,1))/((n-1)*(n-2))]
    v=(h-m).diagonal(axis1=-2,axis2=-1)
    assert v.min()>0
    return v,m


def rows(block,arms,pairs):
    v,m=moment(block)
    stats={}
    levels={}
    for pair in pairs:
        x,y=map(arms.index,pair)
        denom=v[:,y]
        z=(v[:,x]-denom)/denom
        d=(m[:,x,x]+m[:,y,y]-2*m[:,x,y])/denom
        f=(m[:,x,y]-m[:,y,y])/denom
        stats.update({pair+'_'+k:a for k,a in zip(('var','bias','mse','along'),(z,d,z+d,f),strict=True)})
        levels[pair]=dict(ref=denom[0],left=v[0,x],strength=m[0,y,y]/denom[0],partner=m[0,x,x]/denom[0])
    return stats,levels


def examine(data,tag,n=96,draws=10000):
    arms=list('PXS' if tag==115 else 'PRWC')
    seed=tag*10000+2847
    assert data['arms']==arms and data['match']['count']==847 and sum(data['match']['tasks'])==847
    assert data['panel']==PANEL and data['part']=='formal'
    assert data['elapsed_step_ids']==list(range(tag*10000+1000,tag*10000+1000+n))
    out={}
    levels={}
    for side in ('safety','control'):
        items,levels[side]=rows(data['data'][side],arms,PAIR[tag])
        out.update({side+'_'+k:v for k,v in items.items()})
    a=np.stack(list(out.values()),1)
    assert a.shape==(n+1,8*len(PAIR[tag])) and np.isfinite(a).all()
    d=(n-1)*(a[1:].mean(0)-a[1:])
    mag=np.linalg.norm(d,axis=0)
    assert mag.min()>0
    sims=np.random.default_rng(seed).standard_normal((draws,n))@(d/mag)
    c=np.quantile(np.abs(sims).max(1),.95)
    se=mag/(n*(n-1))**.5
    val={k:dict(point=u,se=v,lo=u-c*v,hi=u+c*v) for k,u,v in zip(out,a[0],se,strict=True)}
    return dict(items=val,levels=levels,crit=c,seed=seed,n=n,draws=draws,family=len(val),
                match=data['match'],arms=arms,pairs=PAIR[tag],actor=data['actor'],panel=data['panel'])


def analyze(root,name):
    assert name in ('law','pick')
    tag=115 if name=='law' else 116
    a=name+'Gram'+str(tag)+'formal.json'
    b=name+'Move'+str(tag)+'.json'
    raw=(root/b).read_bytes()
    data=json.loads(raw)
    assert data['source']==sha256((root/a).read_bytes()).hexdigest()
    gram=json.loads((root/a).read_bytes())
    assert data['actor']==gram['actor'] and data['network']==gram['network']
    assert data['arms']==gram['methods']
    out=examine(data,tag)
    out.update(gram=data['source'],file=sha256(raw).hexdigest())
    return out


if __name__=='__main__':
    root,name=sys.argv[1:3]
    json.dump(analyze(Path(root),name),sys.stdout,sort_keys=True,allow_nan=False)
