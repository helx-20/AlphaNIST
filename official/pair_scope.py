"""How much of the observed gradient variance can the chosen paired suffixes affect?"""
import sys
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from mirror_stats import SEED,REPS,norm,metrics
from mirror_table_joint import NAMES,CODE,TRIAL,RISK_INPUT,FIRST
from mirror_table_stats import TABLES

FIELDS=('coverage','gross_i','gross_m','rho','target_rho','ideal_net','target_gap',
        'net_m','cost_paid','net_i','needed_share')
TARGET=.10


def ratios(x):
    b,y=norm(x)
    d=y[...,0,0]/b[...,0]
    v=b[...,1:]
    m=y[...,0,1:]/v
    i=y[...,1,1:]/v
    assert (i>0).all() and (m>0).all() and np.isfinite(d).all()
    rho=1.-m/i
    q=d[...,None]
    coverage=2*i
    ideal=coverage*(1+q)-q
    needed=(TARGET+q)/(1+q)
    target=1.-needed/i
    need=2*needed/(1-rho)
    net=m*(1+q)-q
    z=metrics(x)
    np.testing.assert_allclose(net,-z[...,0],atol=1.e-12)
    np.testing.assert_allclose(ideal-TARGET,i*(1+q)*(target+1),atol=1.e-12)
    np.testing.assert_allclose(net-TARGET,i*(1+q)*(target-rho),atol=1.e-12)
    np.testing.assert_allclose(net-TARGET,(1-rho)*(1+q)*(coverage-need)/2,atol=1.e-12)
    return np.stack((coverage,i,m,rho,target,ideal,ideal-TARGET,net,q*(1-m),-z[...,1],need),axis=-1)


def report(x,seed=SEED,reps=REPS):
    assert x.ndim==3 and x.shape[0]==3 and x.shape[2]==14 and np.isfinite(x).all()
    total=x.sum((0,1))
    ref,arms=norm(total)
    value=ratios(total)
    rng=np.random.default_rng(seed)
    n=x.shape[1]
    draw=np.zeros((reps,14))
    for segment in x:
        for j in range(0,reps,256):
            ids=rng.integers(0,n,(min(256,reps-j),n))
            draw[j:j+len(ids)]+=segment[ids].sum(1)
    obs=ratios(draw)
    sd=obs.std(0,ddof=1)
    assert (sd>0.).all() and np.isfinite(obs).all()
    critical=np.quantile(np.abs((obs-value)/sd).max((1,2)),.95)
    assert np.isfinite(critical) and critical>0.
    results={}
    for i,k in enumerate(('raw','adam')):
        rows=results[k]={}
        for j,name in enumerate(FIELDS):
            a=value[i,j]
            h=sd[i,j]*critical
            rows[name]=dict(value=a,se=sd[i,j],joint=[a-h,a+h])
    return dict(reps=reps,seed=seed,target=TARGET,family=value.size,critical=critical,
                starts=int(total[4]),reference=int(total[0]),base_steps=ref[0],
                cost_m=arms[0,0]/ref[0],cost_i=arms[1,0]/ref[0],values=results)


def main(root,digests):
    assert len(digests) in (1,3) and digests[0]==RISK_INPUT[1]
    tables={}
    seen=set()
    for j,h in enumerate(digests):
        raw=(root/(NAMES[j]+'76formal.json')).read_bytes()
        assert sha256(raw).hexdigest()==h
        a=json.loads(raw)
        assert a['mode']=='formal' and a['version']==CODE[j] and a['decision']==TRIAL
        assert a['count']==288 and a['max_copy']<1.e-5
        assert [(b['index'],b['rank']) for b in a['records']]==[
            (k,r) for k in range(FIRST[j],FIRST[j]+288) for r in (0,1)]
        for field in ('file','initial','rng'):
            new={r[field] for r in a['records']}
            assert len(new)==576 and new.isdisjoint(seen)
            seen.update(new)
        out=report(np.asarray(a['measure']).reshape(3,96,14),SEED+100*j)
        assert out['starts']==a['detail']['openings']==sum(r['new'] for r in a['records'])
        assert out['reference']==a['detail']['reference']
        chosen=a['detail']['union']
        assert chosen==sum(r['union'] for r in a['records'])
        out.update(parent=h,chosen=chosen,share=chosen/out['starts'])
        if not j:
            for axis in ['raw','adam']:
                old=a['stats']['scales'][axis]
                for name,k in [('net_m','opposite'),('net_i','independent')]:
                    test=out['values'][axis][name]
                    assert abs(test['value']+old[k]['value'])<1.e-12
                    assert abs(test['se']-old[k]['se'])<1.e-12
        tables[TABLES[j]]=out
    return tables


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1]),sys.argv[2:]),allow_nan=False,indent=1))
