"""28 simultaneous intervals for the predeclared, exploratory policy-mean check."""
from pathlib import Path
import sys,json
import numpy as np
from sensitivity_shift import AMOUNTS,NAMES,SEAL,DESIGN,POLICY
from sensitivity_read import ACT,PLAN,WIDTH,digest,receipt

KEYS=[f'{stat}_{k}' for stat in ('direction','component') for k in NAMES]+[
      f'{stat}_{a}' for stat in ('improvement','mass') for a in AMOUNTS]
SEED=8802


def vector(t):
    return [t['n'],t['failure'],*t['derivative'],*t['gain'],*[v['delta'] for v in t['data']],
            *[v['shift'] for v in t['data']]]


def metrics(x):
    n=x[:,0:1]
    f=x[:,1:2]
    assert (n>f).all() and (f>0).all() and x.shape[1]==16
    norm=np.broadcast_to(n,(len(x),14)).copy()
    norm[:,3:6]=f*(1.-f/n)
    return x[:,2:]/norm


def validate(w,part,source):
    path=w/f'sensitivityShift{part.capitalize()}88.json'
    z=json.loads(path.read_bytes())
    assert z['plan']==PLAN and z['design']==DESIGN and z['actor']==ACT and z['part']==part
    assert z['operator']==digest(Path(__file__).with_name('sensitivity_shift.py'))
    assert z['input']==source['index'][part] and z['choice']==source['seal']==SEAL
    init=w/f'sensitivity{part.capitalize()}88r2.json'
    assert digest(init)==source['files'][part]
    old=json.loads(init.read_bytes())['rows']
    rows=z['rows']
    assert len(rows)==128
    for r,o in zip(rows,old,strict=True):
        assert all(r[k]==o[k] for k in ('i','rank','raw','n','steps'))
        assert r['failure']==o['fail'] and r['n']==WIDTH
        assert abs(sum(r['gain'])+r['cross']-r['direct'])<1.e-9 and abs(r['direct']-o['g'])<1.e-9
        assert 0<=r['sat']<=WIDTH and 0<=r['used']<=.25*WIDTH+1.e-9
        for d,a in zip(r['data'],AMOUNTS,strict=True):
            assert d['amount']==a and abs(d['delta']+d['wf']-r['failure'])<1.e-8
            assert len(d['top'])==min(r['failure'],10) and sorted(d['top'])==d['top']
            assert 0<d['maximum']<=d['second']**.5+1.e-10
            assert d['maximum']>=max(d['top'],default=0) and (WIDTH+d['shift'])**2<=WIDTH*d['second']+1.e-6
    matrix=np.array([vector(x) for x in rows],dtype=float).reshape(64,2,16).sum(1)
    assert np.isfinite(matrix).all()
    n,f=matrix.sum(0)[:2]
    aux=[]
    for i,a in enumerate(AMOUNTS):
        d=[x['data'][i] for x in rows]
        second=sum(t['second'] for t in d)/n
        mean=1.+sum(t['shift'] for t in d)/n
        top=sorted([v for t in d for v in t['top']])[-10:]
        aux.append(dict(amount=a,second=float(second),mean=float(mean),ess=float(mean**2/second),
                        maximum=max(t['maximum'] for t in d),tail=sum(top)/sum(t['wf'] for t in d)))
    detail=dict(used=float(sum(r['used'] for r in rows)/n),saturated=float(sum(r['sat'] for r in rows)/n),
                interaction=float(sum(r['cross'] for r in rows)/(f*(1.-f/n))),tails=aux)
    return matrix,detail,digest(path)


def compute(matrices,draws=10000):
    rng=np.random.default_rng(SEED)
    boot=[];esti=[]
    for part in POLICY:
        x=matrices[part]
        esti.extend(metrics(x.sum(0,keepdims=True))[0])
        j=rng.integers(len(x),size=(draws,len(x)))
        boot.append(metrics(x[j].sum(1)))
    boot=np.column_stack(boot)
    se=boot.std(0,ddof=1)
    ok=(se>0)&(np.ptp(boot,axis=0)>0)
    stat=np.abs(boot-np.array(esti))[:,ok]/se[ok]
    crit=float(np.quantile(stat.max(1),.95)) if ok.any() else 0.
    terms={}
    for k,part in enumerate(POLICY):
        records=terms[part]={}
        for i,name in enumerate(KEYS):
            j=i+14*k
            m=float(esti[j])
            s=float(se[j]) if ok[j] else None
            records[name]=dict(estimate=m,se=s,lo=m-crit*s if ok[j] else None,hi=m+crit*s if ok[j] else None)
    mass_ok=all(terms[p][f'mass_{a}']['lo'] is not None and
                terms[p][f'mass_{a}']['lo']<=0<=terms[p][f'mass_{a}']['hi'] for p in POLICY for a in AMOUNTS)
    return dict(terms=terms,critical=crit,valid=int(ok.sum()),seed=SEED,draws=draws,mass_ok=mass_ok)


def build(w):
    pre=w/'sensitivityResult88.json'
    source=json.loads(pre.read_bytes())
    matrices={};detail={};hashes={}
    for part in POLICY:
        matrices[part],detail[part],hashes[part]=validate(w,part,source)
    out=compute(matrices)
    out.update(detail=detail,files=hashes,policy=SEAL,design=DESIGN,original=digest(pre),code=digest(Path(__file__)))
    return out


if __name__=='__main__':
    w=Path.cwd()
    out=build(w)
    print(receipt(w/'sensitivityShift88.json',out),out['critical'],out['mass_ok'])
    for part in POLICY:
        for key,v in out['terms'][part].items():
            print(part,key,*(round(t*100,6) if t is not None else None for t in (v['estimate'],v['lo'],v['hi'])))
