"""Paired finite-pool uncertainty for the 24 selection and shuffle diagnostics."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from dense_meter_stats import summarize

CODES='CBE'
SEED=978096
DRAW=10000


def means(y):
    a=np.asarray(y,np.float64)
    n=len(a)
    assert n>=4 and np.isfinite(a).all()
    return np.concatenate((a.mean(0,keepdims=True),(a.sum(0)-a)/(n-1)),axis=0)


def quantities(d,o,w,h):
    t,prod=summarize(d,o)
    v=means(w)
    random=means(h)
    same=means(d)[:,0]
    assert v.shape==t.shape==(len(d)+1,2,3)
    assert random.shape==(len(d)+1,3) and (random>=0).all() and (v>=0).all()
    observed=t+v
    sweep=observed[:,0]
    mini=sweep+random
    avg=prod[:,0]
    out={}
    missing=[]
    for a,b in ((2,0),(2,1),(1,0)):
        name=CODES[a]+CODES[b]+'_'
        bias=avg[:,a,a]+avg[:,b,b]-avg[:,a,b]-avg[:,b,a]
        upper=same[:,a,a]+same[:,b,b]-same[:,a,b]-same[:,b,a]
        assert np.all(upper+1.e-10>=bias)
        for key,score in [('sweep',sweep),('mini',mini)]:
            out[name+key+'_variance']=100*(score[:,a]/score[:,b]-1)
            out[name+key+'_mse']=100*((score[:,a]+bias)/score[:,b]-1)
        out[name+'draw_variance']=100*(observed[:,1,a]/observed[:,1,b]-1)
        out[name+'bias2']=100*bias/sweep[:,b]
        out[name+'bound']=100*upper/sweep[:,b]
        if np.all(avg[:,b,b]>0):
            out[name+'projection']=100*(avg[:,a,b]/avg[:,b,b]-1)
        else:
            missing.append(name+'projection')
    assert len(missing)+len(out)==24
    pieces=dict(sweep=sweep[0].tolist(),mini=mini[0].tolist(),observed=observed[0,1].tolist(),
                shuffle=random[0].tolist(),between=t[0,0].tolist(),within=v[0,0].tolist(),
                products=avg[0].tolist())
    return out,pieces,missing


def passed(table):
    half=all(table['EC_'+k+'_'+t]['hi']< -50 for k in ('sweep','mini') for t in ('mse','variance'))
    lower=table['EB_mini_mse']['hi']<0
    keep='EC_projection' in table and table['EC_projection']['lo']> -10
    limit=table['EC_bound']['hi']<5
    return dict(half=half,below_balance=lower,projection=keep,bound=limit,
                both=half and lower,candidate=half and lower and keep and limit)


def summary(d,o,w,h,draws=DRAW):
    values,pieces,missing=quantities(d,o,w,h)
    full,*deleted=np.stack(list(values.values()),axis=1)
    leave=np.asarray(deleted)
    n=len(leave)
    assert n>=4 and np.isfinite(full).all() and np.isfinite(leave).all()
    z=-(n-1)*(leave-leave.mean(0))
    norm=np.linalg.norm(z,axis=0)
    assert np.all(norm>0)
    se=norm/np.sqrt(n*(n-1))
    g=np.random.default_rng(SEED).standard_normal((draws,n))
    c=float(np.quantile(np.max(np.abs(g@(z/norm)),axis=1),.95))
    table={k:dict(point=float(x),se=float(s),lo=float(x-c*s),hi=float(x+c*s))
           for k,x,s in zip(values,full,se,strict=True)}
    return dict(critical=c,seed=SEED,draws=draws,n=n,rows=table,missing=missing,
                pieces=pieces,passed=passed(table))


def run(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    assert data['part']=='formal' and data['methods']==['time','balance','energy']
    rows=data['rows']
    assert len(rows)==96 and [v['index'] for v in rows]==list(range(978000,978096))
    args=[np.stack([v[k] for v in rows]) for k in ('self','other','within','shuffle')]
    result=summary(*args)
    cards=[c for r in rows for c in r['cards']]
    count=np.sum([[x['count'] for x in v['coverage']] for v in cards],axis=0)
    fail=np.sum([[x['failed'] for x in v['coverage']] for v in cards],axis=0)
    weight=np.sum([[x['mass'] for x in v['coverage']] for v in cards],axis=0)
    energy=np.sum([[x['energy'] for x in v['coverage']] for v in cards],axis=0)
    k=np.arange(5)
    assert count.sum()==k@count==len(cards)*4*4096
    assert fail.sum()==k@fail.sum(1)==sum(x['failed'] for x in cards)
    groups=[g for v in cards for g in v['selection']['groups']]
    np.testing.assert_allclose(energy.sum(),sum(g['original_energy'] for g in groups),rtol=1.e-10)
    np.testing.assert_allclose(k@energy,sum(g['final_energy'] for g in groups),rtol=1.e-10)
    audit=dict(count=count.tolist(),failed=fail.tolist(),mass=weight.tolist(),energy=energy.tolist(),
               average_replaced=float(np.mean([g['replaced'] for g in groups])),
               relative_Q=sum(g['final'] for g in groups)/sum(g['original'] for g in groups),
               peak_grad_gap=max(z['relative_sweep'] for c in cards for m in c['entries'].values() for z in m))
    return dict(source=sha256(raw).hexdigest(),actor=data['actor'],codes=CODES,audit=audit,**result)


if __name__=='__main__':
    result=run(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
        f.write('\n')
    print(result['critical'],result['passed'])
    for k,x in result['rows'].items():
        print(k,*(round(x[h],4) for h in ('point','lo','hi')))
