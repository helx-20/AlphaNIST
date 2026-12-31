"""Projected-strength checks with no division by a weak estimated inner product in tests."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import law_stats,pick_stats,piece_stats

LIBS={115:law_stats,116:pick_stats,118:piece_stats}
TAGS=dict(law=115,pick=116,piece=118)
from cache_stats import moments


def compare_values(V,U,B,A,C):
    assert (U>0).all() and (V>0).all()
    p=U+A
    out=dict(B=B/V,C=C/V)
    for code,h in [('gain',1.),('half',.5)]:
        out[code+'_var']=C/np.sqrt(U*V)-B/(V*h**.5)
        t=B+h*V
        out[code+'_error']=C/np.sqrt(p*V)-B/np.sqrt(t*V) if t.min()>0 and p.min()>0 else None
    v,w,b,a,c=[float(x[0]) for x in (V,U,B,A,C)]
    fit={}
    if b>0 and c>0:
        factor=b/c
        fit=dict(factor=factor,var=w*factor**2/v,error=((w+a)*factor**2-b)/v)
    return out,dict(ref=v,left=w,B=b,C=c,A=a,matched=fit)


def inspect(rows,lib,boots=10000):
    stats={}
    skipped=[]
    detail={}
    n=len(rows)
    assert n>=4 and lib in LIBS.values()
    number=next(k for k,v in LIBS.items() if v is lib)
    for x,y in lib.PAIRS:
        var,cross,q,_=moments(list(lib.pairrows(rows,x,y)))
        for name,t,v in [('sweep',0,var[:,0]),('mini',0,var[:,0]+q),('update',2,var[:,2])]:
            r=x+y+'_'+name
            h=cross[:,t]
            values,detail[r]=compare_values(v[:,0],v[:,1],h[:,0,0],h[:,1,1],(h[:,1,0]+h[:,0,1])*.5)
            for k,z in values.items():
                key=r+'_'+k
                if z is None:
                    skipped.append(key)
                else:
                    stats[key]=z
    z=np.stack(list(stats.values()),axis=1)
    assert z.shape[0]==n+1 and np.isfinite(z).all()
    diff=(n-1)*(z[1:].mean(0)-z[1:])
    scale=np.linalg.norm(diff,axis=0)
    good=scale>0
    seed=number*10000+5096
    gen=np.random.default_rng(seed)
    assert good.any()
    critical=float(np.quantile(abs(gen.standard_normal((boots,n))@(diff[:,good]/scale[good])).max(1),.95))
    items={}
    for k,w,s,g in zip(stats,z[0],scale/np.sqrt(n*(n-1)),good,strict=True):
        if not g:
            skipped.append(k)
        else:
            items[k]=dict(point=w,se=s,lo=w-critical*s,hi=w+critical*s)
    family=54 if number==115 else 108
    assert len(items)+len(set(skipped))==family
    def ok(k):
        return k in items and items[k]['lo']>0
    for r,d in detail.items():
        d['direction']=all(ok(r+'_'+k) for k in ('B','C'))
        for tag in ['gain','half']:
            d[tag]=d['direction'] and all(ok(r+'_'+tag+'_'+k) for k in ('var','error'))
        if d['direction']:
            assert d['matched']
    return dict(tag=number,family=family,n=n,seed=seed,draws=boots,critical=critical,
                pairs=[''.join(t) for t in lib.PAIRS],detail=detail,items=items,skipped=skipped)


def analyze(root,name):
    number=TAGS[name]
    lib=LIBS[number]
    source=(root/f'{name}Gram{number}formal.json').read_bytes()
    result=(root/f'{name}Results{number}.json').read_bytes()
    data=json.loads(source)
    ref=json.loads(result)
    assert ref['source']==sha256(source).hexdigest() and ref['paired']==len(data['rows'])==96
    assert data['part']=='formal' and data['methods']==list(lib.ARMS)
    first=number*10000+(5000 if number==118 else 1000)
    assert [r['index'] for r in data['rows']]==list(range(first,first+96))
    if number==118:
        assert ref['seed']==lib.SEED and ref['family']==120
    report=inspect(data['rows'],lib)
    for k,q in report['detail'].items():
        x,y=k[:2]
        t=k[3:]
        np.testing.assert_allclose([q['ref'],q['left']],ref['levels'][x+'_'+y][t],rtol=1.e-10)
        if t!='mini':
            np.testing.assert_allclose([q['B'],q['C']],[ref['items'][x+'_'+y+'_'+t+'_'+j]['point'] for j in ('B','C')],rtol=1.e-10,atol=1.e-13)
    report.update(gram=sha256(source).hexdigest(),result=sha256(result).hexdigest())
    return report


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1]),sys.argv[2]),sort_keys=True,allow_nan=False))
