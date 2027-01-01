"""Stratified delete-one calculations for fixed training archives, six draws and 20 PPO steps."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys,json
import numpy as np
from six_select import ACTOR,NETS,TABLE,CODE,RATIO,ARMS,schedule
from cache_stats import moments,scores
from center_signal import compare_values

SEED=971924
PAIRS=tuple((a,b) for b,a in combinations(ARMS,2))


def two(rows,a,b):
    ids=[ARMS.index(b),ARMS.index(a)]
    for row in rows:
        z={}
        for k in ('self','other'):
            x=np.asarray(row[k],float)
            assert x.shape==(3,6,6)
            z[k]=x[:,ids][:,:,ids]
        for k in ('shuffle','order'):
            x=np.asarray(row[k],float)
            assert x.shape==(6,)
            z[k]=x[ids]
        yield z


def strata(estimates):
    # First element is the full point. Deleting a row changes only its own stratum.
    x=np.stack(estimates)
    h=len(x)
    ref=x[:,0].mean(0,keepdims=True)
    return np.concatenate([ref,*[ref+(q[1:]-q[:1])/h for q in x]])


def pairlaw(groups,a,b):
    estimates=[moments(list(two(rows,a,b))) for rows in groups]
    assert len({len(rows) for rows in groups})==1
    return tuple(strata(x) for x in zip(*estimates,strict=True))


def joint(values,absent,h,n,count,boots):
    assert len(values)+len(absent)==count
    labels=list(values)
    x=np.column_stack(list(values.values()))
    assert x.shape==(1+h*n,len(labels)) and np.isfinite(x).all()
    y=x[1:].reshape(h,n,-1)
    z=(y.mean(1,keepdims=True)-y).reshape(h*n,-1)*np.sqrt((n-1)/n)
    se=np.linalg.norm(z,axis=0)
    good=se>0
    assert good.any()
    draws=np.random.default_rng(SEED).standard_normal((boots,h*n))
    critical=float(np.quantile(np.abs(draws@(z[:,good]/se[good])).max(1),.95))
    out={}
    missing=list(absent)
    for k,m,s in zip(labels,x[0],se,strict=True):
        if s>0:
            out[k]=dict(point=float(m),se=float(s),lo=float(m-critical*s),hi=float(m+critical*s))
        else:
            missing.append(k)
    assert len(out)+len(set(missing))==count and not set(out).intersection(missing)
    return dict(critical=critical,family=count,missing=missing,items=out)


def compare(groups,boots=10000):
    h=len(groups)
    n=len(groups[0])
    assert n>=4 and all(len(g)==n for g in groups)
    raw={}
    matched={}
    levels={}
    factors={}
    skip=[]
    absent=[]
    for a,b in PAIRS:
        name=a+b
        var,cross,q,u=pairlaw(groups,a,b)
        values,nan,levels[name]=scores(var,cross,q,u)
        raw.update({name+'_'+k:v for k,v in values.items()})
        skip.extend(name+'_'+k for k in nan)
        for label,j,v in [('sweep',0,var[:,0]),('mini',0,var[:,0]+q),('update',2,var[:,2])]:
            tag=name+'_'+label
            c=cross[:,j]
            x,factors[tag]=compare_values(v[:,0],v[:,1],c[:,0,0],c[:,1,1],(c[:,0,1]+c[:,1,0])*.5)
            for k,r in x.items():
                key=tag+'_'+k
                if r is None:
                    absent.append(key)
                else:
                    matched[key]=r
            np.testing.assert_allclose(levels[name][label],[factors[tag][k] for k in ('ref','left')],rtol=1e-11)
    base=joint(raw,skip,h,n,300,boots)
    tuned=joint(matched,absent,h,n,270,boots)
    def test(data,key,limit,positive):
        r=data['items'].get(key)
        if r is None:
            return False
        return r['lo']>limit if positive else r['hi']<limit
    verdict={}
    for tag,info in factors.items():
        direction=all(test(tuned,tag+'_'+k,0.,True) for k in 'BC')
        assert not direction or info['matched']
        v=dict(direction=direction)
        for kind,limit in [('gain',0.),('half',-.5)]:
            v['raw_'+kind]=all(test(base,tag+'_'+k,limit,False) for k in ('variance','error'))
            v['matched_'+kind]=direction and all(test(tuned,tag+'_'+kind+'_'+k,0.,True) for k in ('var','error'))
            v['both_'+kind]=v['raw_'+kind] and v['matched_'+kind]
        verdict[tag]=v
    return dict(seed=SEED,boots=boots,strata=h,per=n,pairs=list(levels),order='base_then_candidate',
                levels=levels,raw=base,matched=tuned,factors=factors,verdict=verdict)


def read(paths):
    assert len(paths)==4
    source=[]
    rows=[]
    warm=[]
    for g,path in zip(range(0,8,2),paths,strict=True):
        body=path.read_bytes()
        x=json.loads(body)
        assert x['part']=='formal' and x['gpu']==[g,g+1]
        assert x['methods']==list(ARMS) and x['labels']==['sweep','first','update']
        assert (x['actor'],x['network'],x['table'],x['ratio'],x['code'])==(ACTOR,NETS,TABLE,RATIO,CODE)
        assert x['size']==1749136
        donor,ticks,ix=schedule('formal',g)
        assert [r['index'] for r in x['rows']]==list(ix)
        assert len(x['warm'])==2 and all(p['index']==donor and p['nsteps']==ticks for p in x['warm'])
        for rec in x['rows']:
            assert len(rec['pools'])==len(rec['cards'])==2
            for rank,(p,c) in enumerate(zip(rec['pools'],rec['cards'],strict=True)):
                assert p['rank']==rank and p['index']==rec['index'] and p['loaded']==x['warm'][rank]['frozen']
                assert p['prefix']==ticks and p['nsteps']==480 and p['from_warm']>0
                assert all(y['first_rng']==p['first_rng'] and y['initial']==p['initial'] for y in c.values())
                assert all(y['table']==p['table']==TABLE and y['mode']==m for m,y in c.items())
        source.append(dict(file=path.name,sha=sha256(body).hexdigest(),log=x['raw_log']))
        warm.extend(x['warm'])
        rows.append(x['rows'])
    allrows=[r for group in rows for r in group]
    assert len(set(r['vector'] for r in allrows))==192 and len({w['frozen'] for w in warm})==8
    inp=[p for r in allrows for p in r['pools']]
    for k in ('seed','first_rng','coin','resets','initial'):
        assert len({z[k] for z in inp+warm})==392
    cards=[c for r in allrows for c in r['cards']]
    for key in ('parameter','lr'):
        assert len({x[m][key] for x in cards for m in ARMS})==1
    return source,rows


def coverage(groups):
    cards=[(c,p) for rows in groups for r in rows for c,p in zip(r['cards'],r['pools'],strict=True)]
    segment=sum(np.array(p['segment']) for c,p in cards)
    aux=dict(samples=len(cards),segment=segment.tolist(),fail=sum(p['failed'] for c,p in cards),
             possible=sum(p['available'] for c,p in cards),loaded=sum(p['from_warm'] for c,p in cards),
             new=sum(p['from_batch'] for c,p in cards),max_error=max(p['recovery']['max_error'] for c,p in cards))
    assert int(segment[:,2:].sum())==aux['fail'] and int(segment[:,0].sum())==len(cards)*4096*128
    coverage={}
    for m in ARMS:
        cases=[(c[m],p) for c,p in cards]
        total=sum(c['gradient']['mass'] for c,p in cases)
        def avg(fn):
            return float(np.mean([fn(c,p) for c,p in cases]))
        coverage[m]=dict(fail=sum(c['gradient']['failure'] for c,p in cases),
              expected=sum(c['expected_fail'] for c,p in cases),weight=total/(len(cards)*4096*32),
              corrected=sum(c['after'] for c,p in cases)/total,min_q=min(c['qmin'] for c,p in cases),
              max_q=max(c['qmax'] for c,p in cases),peak=max(c['max_weight'] for c,p in cases),
              gap=max(c['direct'] for c,p in cases),mean=avg(lambda c,p:c['gradient']['mean']-p['mean']),
              ratio=avg(lambda c,p:c['gradient']['std']/p['sd']),cost=avg(lambda c,p:p['predicted'][m]),
              share=avg(lambda c,p:p['share'][m]))
    return dict(pool=aux,coverage=coverage)


def analyze(paths):
    source,groups=read(paths)
    out=compare(groups)
    return dict(**out,**coverage(groups),sources=source)


if __name__=='__main__':
    data=analyze([Path(f) for f in sys.argv[1:-1]])
    with open(sys.argv[-1],'x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False,indent=1)
        f.write('\n')
    print('192 pools',data['raw']['critical'],data['matched']['critical'])
