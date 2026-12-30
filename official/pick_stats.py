"""Synchronous leave-one uncertainty for four on-policy sample selection procedures."""
import sys,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from cache_stats import moments,scores

SEED=1161096
ARMS=('P','R','W','C')
PAIRS=(('W','R'),('C','R'),('W','P'),('C','P'),('R','P'),('C','W'))


def pairrows(rows,a,b):
    j=[ARMS.index(b),ARMS.index(a)]
    for r in rows:
        v={}
        for k in ('self','other'):
            x=np.asarray(r[k],dtype=np.float64)
            assert x.shape==(3,4,4)
            v[k]=x[:,j][:,:,j]
        for k in ('shuffle','order'):
            y=np.asarray(r[k],dtype=np.float64)
            assert y.shape==(4,)
            v[k]=y[j]
        yield v


def compare(rows,boots=10000):
    out={}
    levels={}
    missing=[]
    for a,b in PAIRS:
        name=a+'_'+b
        z,absent,value=scores(*moments(list(pairrows(rows,a,b))))
        out.update({name+'_'+k:v for k,v in z.items()})
        missing.extend(name+'_'+k for k in absent)
        levels[name]=value
    assert len(out)+len(missing)==120
    keys=list(out)
    x=np.stack(list(out.values()),axis=1)
    assert len(x)==len(rows)+1 and np.isfinite(x).all()
    n=len(rows)
    d=(n-1)*(x[1:].mean(0)-x[1:])
    scale=np.linalg.norm(d,axis=0)
    good=scale>0.
    assert good.any()
    z=np.random.default_rng(SEED).standard_normal((boots,n))@(d[:,good]/scale[good])
    crit=float(np.quantile(np.abs(z).max(1),.95))
    result={}
    for k,v,e,ok in zip(keys,x[0],scale/np.sqrt(n*(n-1)),good,strict=True):
        if not ok:
            missing.append(k)
        else:
            result[k]=dict(point=float(v),se=float(e),lo=float(v-crit*e),hi=float(v+crit*e))
    gate={}
    for key in levels:
        for tag in ('sweep','mini','update'):
            p=key+'_'+tag
            items=[result.get(p+'_'+k) for k in ('variance','error')]
            g=dict(improves=False,halves=False,worsens=False)
            if all(items):
                upper=max(z['hi'] for z in items)
                g.update(improves=upper<0.,halves=upper<-.5,worsens=min(z['lo'] for z in items)>0.)
            if tag!='mini':
                g['direction']=p+'_projection' in result and all(result.get(p+'_'+k,{}).get('lo',0)>0 for k in 'BC')
            gate[p]=g
    assert len(result)+len(set(missing))==120
    return dict(seed=SEED,boots=boots,family=120,paired=n,critical=crit,items=result,missing=missing,
                levels=levels,gate=gate,level_order='reference_then_alternative')


def analyze(path):
    raw=path.read_bytes()
    x=json.loads(raw)
    assert x['part']=='formal' and x['methods']==list(ARMS)
    assert x['labels']==['sweep','first','update'] and x['size']==1749136
    assert x['actor']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    assert x['network']=='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a'
    assert x['target']=='c46504736b4099bf929691c3fd2200341b2c68682b52280980d0911505b262f4'
    assert x['table']=='bdcda13a910266769eba1949924ddc193a27c7e810556fc1c8286315c2697889'
    rows=x['rows']
    assert [row['index'] for row in rows]==list(range(1161000,1161096))
    assert len({row['vector'] for row in rows})==96
    arr=[card for r in rows for card in r['cards']]
    assert len(arr)==192
    coverage={}
    for k in ARMS:
        cards=[s[k] for s in arr]
        assert len({r['first_rng'] for r in cards})==192
        assert all(r['table']==x['table'] for r in cards)
        nt=192*4096*32
        pools=[p for r in rows for p in r['pools']]
        assert len({p['features'] for p in pools})==192
        assert all(c['mode']==k and c['initial']==p['initial'] for c,p in zip(cards,pools,strict=True))
        mass=sum(c['gradient']['mass'] for c in cards)
        coverage[k]=dict(fail=sum(s['gradient']['failure'] for s in cards),
                        mean_weight=float(mass/nt),weighted_fail=sum(s['after'] for s in cards)/mass,
                        expected_fail=sum(s['expected_fail'] for s in cards),
                        mean_std=float(np.mean([s['gradient']['std'] for s in cards])),
                        mean_advantage=float(np.mean([s['gradient']['mean'] for s in cards])),
                        std_vs_pool=float(np.mean([s['gradient']['std']/p['sd'] for s,p in zip(cards,pools,strict=True)])),
                        predicted=float(np.mean([p['predicted'][k] for p in pools])),
                        min_inclusion=min(c['qmin'] for c in cards),max_inclusion=max(c['qmax'] for c in cards),
                        max_weight=max(c['max_weight'] for c in cards))
    out=compare(rows)
    return dict(**out,coverage=coverage,source=sha256(raw).hexdigest())


if __name__=='__main__':
    a=analyze(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(a,f,sort_keys=True,allow_nan=False,indent=1)
        f.write('\n')
    print('96 paired',a['critical'],a['missing'])
    for k,v in a['items'].items():
        if k.endswith(('variance','error','order','remainder','shuffle')):
            print(k,*(round(v[j]*100,4) for j in ('point','lo','hi')))
