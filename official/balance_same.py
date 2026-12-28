"""Same-projection sensitivity analysis on the sealed cross-bank moments. No training change."""
from pathlib import Path
import json,sys
import numpy as np
from balance_cross_stats import NAMES,EDGES,components,stack,digest,FILES,run as archived

SEED=980099
METRICS=('signal','dot','v','mse','v100','v50','mse100','mse50')


def projected(a,b,c,w):
    # a, b, c: two mean squares and their dot product, all divided by the original variance.
    # w is new/original variance. The residual keeps its sign (U-statistics can be negative).
    assert np.all(np.isfinite([a,b,c,w])) and np.min(w)>0
    p=w*a*a
    q=p+a*(a*b-c*c)
    r=c*c
    data=dict(signal=a,dot=c,v100=p-r,v50=p-.5*r,mse100=q-r,mse50=q-.5*r)
    if np.min(a)>0 and np.min(c)>0:
        data.update(v=100*(p/r-1),mse=100*(q/r-1))
    return data


def contrasts(x,y,t):
    orig,trial,oldsq,newsq,cross=components(x,y,t)
    result={}
    for i,scale in enumerate(NAMES):
        for tag,j,k in EDGES:
            den=orig[:,i,j]
            assert den.min()>0
            a,b,c,w=oldsq[:,i,j,j]/den,newsq[:,i,k,k]/den,cross[:,i,j,k]/den,trial[:,i,k]/den
            rows=projected(a,b,c,w)
            for key in METRICS:
                if key in rows:
                    result[f'{scale}_{tag}_{key}']=rows[key]
    return result


def intervals(x,y,t,draws=10000):
    n,m=len(x[0]),len(y[0])
    values=contrasts(x,y,t)
    table=np.stack(list(values.values()),1)
    assert table.shape==(1+n+m,len(values)) and np.isfinite(table).all()
    parts=[]
    for arr in (table[1:1+n],table[1+n:]):
        parts.append((arr.mean(0)-arr)*np.sqrt((len(arr)-1)/len(arr)))
    influence=np.concatenate(parts)
    se=np.linalg.norm(influence,axis=0)
    assert se.min()>0
    rng=np.random.default_rng(SEED)
    z=rng.standard_normal((draws,n+m))@(influence/se)
    q=float(np.quantile(np.abs(z).max(1),.95))
    out={k:dict(point=p,se=s,lo=p-q*s,hi=p+q*s) for k,p,s in zip(values,table[0],se,strict=True)}
    verdicts={}
    for scope in NAMES:
        for name,_,_ in EDGES:
            key=scope+'_'+name
            value=lambda k:out[key+'_'+k]
            ok=value('signal')['lo']>0 and value('dot')['lo']>0 and key+'_v' in out
            verdicts[key]=dict(identified=bool(ok),below={k:bool(ok and value(k)['hi']<0) for k in ('v100','v50','mse100','mse50')})
    return dict(items=out,n=[n,m],family=len(out),seed=SEED,draws=draws,critical=q,verdicts=verdicts)


def run(root):
    f=root/'crossStats97.json'
    prior=json.loads(f.read_bytes())
    check=archived(root)
    assert check['inputs']==prior['inputs'] and check['items'].keys()==prior['items'].keys()
    for name,row in check['items'].items():
        for col,v in row.items():
            np.testing.assert_allclose(v,prior['items'][name][col],rtol=1.e-9,atol=1.e-11)
    x,y=(stack(json.loads((root/p).read_bytes())['rows']) for p in FILES)
    terms=json.loads((root/'crossGram97.json').read_bytes())
    return dict(**intervals(x,y,terms),inputs={**check['inputs'],f.name:digest(f)})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,indent=2,allow_nan=False))
