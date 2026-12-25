"""Independently reassemble prices, per-episode coefficients, choices and all contrasts."""
import json,hashlib
import numpy as np
from drift_fork_stats import compare,identical,KEYS
from drift_order import NAMES,SAME,IDENTITY,TRAINING,PRECISION,PARENT,QUOTE,PILOT,FORMAL,prices
from drift_read import CODE,OLD_FORMAL
from stream_stats import normalize
from refit_stats import PAIRS
from stream_evidence import METRICS


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-9)


def fields(a):
    d=a['detail']
    rows=a['records']
    t=np.asarray(a['measure'])
    n=a['count']
    assert t.shape==(n,17) and len(rows)==2*n and len(a['arms'])==4
    total=t.sum(0)
    close(normalize(total),d['mean'])
    for name,b in [('reference','reference'),('openings','new'),('quota','quota'),('union','union')]:
        assert d[name]==sum(k[b] for k in rows)
    assert (d['reference'],d['openings'])==(total[0],total[4])
    counts=np.asarray([v['counts'] for v in rows]).sum(0)
    for i,arm in enumerate(a['arms']):
        z=d['schedules'][arm]
        assert z['n']==counts[i] and z['n']+z['short']+z['blocked']==d['quota']
        close(z['real'],total[5+3*i:8+3*i])
        close(np.asarray(z['parts']).sum(1),z['real'][1:])
        assert sum(z['steps'])==2*z['real'][0]
        assert len(z['by_age'])==len(d['ages'])-1
        for k in ('by_age','by_task','by_phase'):
            assert sum(b['n'] for b in z[k])==z['n']
            for col in ('pred','real'):
                close(np.sum([b[col] for b in z[k]],0),z[col])
        for j in range(i):
            v=d['schedules'][a['arms'][j]]
            entry=d['changes'][arm+'_minus_'+a['arms'][j]]
            x=np.asarray(entry['movement'])
            assert x.shape==(5,8)
            assert (x[:,:2]>=0).all() and (x[:,:2]==np.floor(x[:,:2])).all()
            assert x[0,0]==x[0,1]==d['overlap'][i][j]==d['overlap'][j][i]
            assert (x[:3,0]==x[:3,1]).all() and x[3,1]==x[4,0]==0.
            assert np.array_equal(x[0,2:5],x[0,5:8])
            assert x[:,0].sum()==z['n'] and x[:,1].sum()==v['n']
            close(x[:,2:5].sum(0),z['real'])
            close(x[:,5:8].sum(0),v['real'])
    return t


def compute(d):
    c,raw,adam,*rest=d['mean']
    h=np.asarray(rest).reshape(4,3)
    assert min(c,raw,adam)>0.
    return (1.+h[:,:1]/c)*(1.-h[:,1:]/np.array([raw,adam]))-1.


def crosscheck(old,a):
    z=a['stats']
    s=compute(old['detail'])
    r=compute(a['detail'])
    combos=np.stack([r[i]-(r[j] if j>=0 else 0.) for i,j in PAIRS])
    change=r[:2]-s[[0,3]]
    expected=np.vstack((combos,change,change[1]-change[0]))
    assert expected.shape==(13,2)
    for j,k in enumerate(KEYS):
        if z['invalid']:
            assert not z['scales'] and not z['verdict']
            break
        for b,m in enumerate(METRICS):
            q=z['scales'][m][k]
            close(q['value'],expected[j,b])
            if q['joint'] is not None:
                close(q['joint'],expected[j,b]+np.array([-1,1])*q['se']*z['critical'])
            if j<10:
                close(sum(a['detail']['changes'][k]['by_age'][m]),q['value'])
    again=compare(np.asarray(old['measure']).reshape(3,96,17),np.asarray(a['measure']).reshape(3,96,17),
                  identical(a['detail']))
    assert z.keys()==again.keys()
    for k in z:
        if k=='scales':
            for m in METRICS:
                if z['invalid']:
                    assert not z[k] and not again[k]
                    break
                assert set(z[k][m])==set(again[k][m])==set(KEYS)
                for key,q in z[k][m].items():
                    e=again[k][m][key]
                    assert q.keys()==e.keys() and q['direction']==e['direction']
                    close([q['value'],q['se']],[e['value'],e['se']])
                    if e['joint'] is None:
                        assert q['joint'] is None
                    else:
                        close(q['joint'],e['joint'])
        elif k in ('critical','mean72','mean80') and again[k] is not None:
            close(z[k],again[k])
        else:
            assert z[k]==again[k]


def validate(folder):
    old=folder/'trial76formal.json'
    assert sha(old)==OLD_FORMAL
    prior=json.loads(old.read_bytes())
    assert tuple(prior[k] for k in ('policy','nets','table','risk'))==TRAINING
    assert prior['arms']==['old32','old8','new32','new8']
    fields(prior)
    files=[folder/('drift76'+k+'.json') for k in ('price','pilot','formal')]
    t,h,a=[json.loads(f.read_bytes()) for f in files]
    rates=prices(files[0],sha(files[0]),a['center']['sha'],CODE)
    seen={d['rng'] for d in prior['records']}
    for mode,x,b,n in [('price',t,QUOTE,32),('pilot',h,PILOT,4),('formal',a,FORMAL[0][1],288)]:
        assert x['mode']==mode and x['version']==CODE and x['precision']==PRECISION
        assert x['count']==n and x['old']==OLD_FORMAL and x['parent']==PARENT
        assert x['arms']==list(NAMES) and tuple(x['training'])==TRAINING
        assert tuple(x[k] for k in ('policy','nets','table','risk'))==IDENTITY
        assert x['center']==a['center'] and x['check']==a['check']
        assert x['model']==prior['decision']
        for k in ('material','head','pin','refit','holdout','window','horizon','times','early'):
            assert x[k]==prior[k],k
        assert x['decision']==('0'*64 if mode=='price' else sha(files[0]))
        assert x['trial']==(sha(files[1]) if mode=='formal' else None)
        assert tuple(x['rates'])==(SAME if mode=='price' else rates)
        assert [(r['index'],r['rank']) for r in x['records']]==[(i,j) for i in range(b,b+n) for j in range(2)]
        assert len({r['initial'] for r in x['records']})==2*n
        for r in x['records']:
            assert r['rng'] not in seen
            seen.add(r['rng'])
        fields(x)
        detail=x['detail']
        assert detail['offered']==n*2*8*16==detail['space_shortfall']+detail['quota']
    assert 0.<=h['max_gap']<.001 and 0.<=h['max_copy']<1.e-5 and 0.<=h['max_forecast']<.1
    assert a['center']['indices']==list(range(19000,19016))
    crosscheck(prior,a)
    return prior,t,h,a
