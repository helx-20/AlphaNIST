"""Matched two-machine, two-measure 48-way bootstrap for the locked finite corrections."""
from pathlib import Path
import sys,json
import numpy as np
from matrix_score import LAWS,KEYS,POLICIES,OLD,TASKS,ACT,BUNDLE,INDEX,PLAN,PARTS,WIDTH,CHOICE,digest,receipt
from probe_stats import intervals

SEAL='0a1e4b3d4a111de41e5c2b9eeb9ffc60f211dbbde788c7a10f3e658e74a1364d'
PAIRS=(('b3','two'),('b3','zero'),('b3','three'),('b2','two'),('b2','zero'),
       ('three','two'),('two','zero'),('b3','b2'))
TERMS=tuple(a+'-'+b for a,b in PAIRS)+tuple('mass-'+m for m in POLICIES[1:])
SEED=92123
HERE=Path(__file__).resolve().parent
MACHINES=('hold','check')


def table(x):
    """All numerator sums in paired order, reported as percentage points per n starts."""
    assert x.shape[-2:]==(len(POLICIES),len(KEYS))
    v={label:x[...,j,:] for j,label in enumerate(POLICIES)}
    gains=[v[b][...,4]-v[a][...,4] for a,b in PAIRS]
    masses=[v[label][...,1]-v[label][...,0] for label in POLICIES[1:]]
    return np.stack(gains+masses,axis=-1)*100.


def analyze(blocks,same,reps=10000):
    # Each machine has exactly the same number of starts in all paired batches.
    rng=np.random.default_rng(SEED)
    points={}
    draws={}
    special=set()
    for machine in MACHINES:
        a=blocks[machine]
        assert a.shape==(64,2,len(TERMS)) and np.isfinite(a).all()
        indices=rng.integers(len(a),size=(reps,len(a)))
        boot=a[indices].mean(1)
        for l,law in enumerate(LAWS):
            for j,name in enumerate(TERMS):
                key=f'{machine}_{law}_{name}'
                points[key]=a[:,l,j].mean()
                draws[key]=boot[:,l,j]
                if name in same:
                    assert (a[:,l,j]==0.).all()
                    special.add(key)
    assert len(points)==48
    out=intervals(points,draws,list(points))
    for key in special:
        item=out['items'][key]
        assert item['pp']==item['se']==0. and item['joint'] is None
        item.update(direction='identical',joint=[0.,0.])
    out.update(seed=SEED,reps=reps,identical=sorted(special),
               active=sum(r['se']>1.e-11 for r in out['items'].values()))
    return out


def decision(out):
    test=out['items']
    def clear(machine,term):
        row=test[f'{machine}_p_{term}']
        return row['joint'] is not None and row['joint'][0]>0.
    mass=all(v['joint'] is not None and v['joint'][0]<=0.<=v['joint'][1]
             for k,v in test.items() if '_mass-' in k)
    trial=mass and all(clear(m,t) for m in MACHINES for t in ('b3-two','b3-zero'))
    direction=trial and all(clear(m,'b3-three') for m in MACHINES)
    return dict(mass_ok=mass,test_b3=trial,direction=direction)


def diagnostic(q,top,peak,n):
    length=q[0]
    assert length>0. and n>0
    assert q[1]>0. and q[1]**2<=n*q[3]+1.e-5
    assert q[4]>0. and 0.<top.sum()<=q[4]+1.e-8 and top.shape==(10,)
    return dict(mean=float(q[1]/n),second=float(q[2]/n),actual2=float(q[3]/n),
                ess=float(q[1]**2/(n*q[3])),peak=float(peak),
                worst10=float(top.sum()/q[4]),fail=float(q[4]/n),safety=float(q[5]/n),
                timeout=float(q[6]/n),cost=float(q[7]/n))


SOURCES=dict(hold='453f6cf66bce1ea611de65a8671541789b5cfb6ef3db92caef74afa1806ef5cd',check='873e6fa93d50a83e467603acb750ece00693f28c5fb33ab01514ab1e340fb411')
CARDS=dict(hold='dd82e65d2ea311a673adaa46ee993cca6fb50d72073f54c3d1155e5bb132a54c',check='f5b5fad0d859b08a02fcff31befa5d0f07c7f681b9e65bf24dc1d89e5b5b04cf')


def validate(w,part):
    src=w/f'matrix{part.capitalize()}92.json'
    assert digest(src)==SOURCES[part]
    d=json.loads(src.read_bytes())
    assert d['part']==part and d['definition']==digest(HERE/'matrix_score.py')
    assert d['protocol']==PLAN and d['actor']==ACT and d['head']==BUNDLE and d['index']==INDEX[part]
    assert d['choice']==CHOICE and d['previous']==OLD[part] and d['cards']==CARDS[part]
    assert tuple(d['keys'])==KEYS and tuple(d['rules'])==POLICIES and tuple(d['tasks'])==TASKS
    assert tuple(d['laws'])==LAWS and len(d['rows'])==128
    rows=d['rows']
    for j,r in enumerate(rows):
        assert (r['i'],r['rank'])==(PARTS[part][1]+j//2,j%2)
    assert len({r['raw'] for r in rows})==128
    a,b,c,y,diff=[np.array([r[k] for r in rows]) for k in ('sums','top','peak','counts','diff')]
    assert a.shape==(128,2,5,5,8) and b.shape==(128,2,5,10) and c.shape==(128,5)
    assert y.shape==(128,5,3) and diff.shape==(128,4)
    assert all(np.isfinite(v).all() for v in (a,b,c,y,diff))
    assert (y.sum((1,2))==WIDTH).all() and (y>=0).all() and (a>=-1.e-12).all()
    assert (np.diff(b,axis=-1)>=0.).all() and (b>=0).all() and (c>=0.).all()
    np.testing.assert_array_equal(a[:,:,:,2],a[:,:,:,4])
    np.testing.assert_array_equal(b[:,:,2],b[:,:,4])
    np.testing.assert_array_equal(a[:,1,:,0,4],y[:,:,1:].sum(-1))
    np.testing.assert_array_equal(a[:,1,:,0,0],y.sum(2))
    np.testing.assert_array_equal(a[:,1,:,:,2],a[:,1,:,:,3])
    np.testing.assert_array_equal(a[:,:,:,0,0],a[:,:,:,0,1])
    assert (np.ptp(a[...,0],axis=3)==0.).all()
    np.testing.assert_allclose(a[...,4],a[...,5]+a[...,6],rtol=1.e-12)
    assert (b.sum(-1)<=a[...,4].sum(2)+1.e-8).all()
    assert (b[:,1,:,-1]<=c+1.e-12).all()
    n=len(rows)*WIDTH
    totals=a.sum((0,2))
    peaks=c.max(0)
    diag={}
    contribution=table(a.sum(0))/n
    assert contribution.shape==(2,5,len(TERMS))
    for l,law in enumerate(LAWS):
        diag[law]={}
        for j,label in enumerate(POLICIES):
            t=np.sort(b[:,l,j,:].ravel())[-10:]
            diag[law][label]=diagnostic(totals[l,j],t,peaks[j],n)
    x=table(a.sum(2)).reshape(64,2,2,len(TERMS)).sum(1)/(2.*WIDTH)
    np.testing.assert_allclose(x.mean(0),contribution.sum(1),atol=1.e-12,rtol=1.e-12)
    report=dict(n=n,counts=y.sum(0).tolist(),contributions=contribution.tolist(),diagnostics=diag,
                replay_max=np.abs(diff).max(0).tolist(),replay_pp=float(100.*diff[:,0].sum()/n))
    return x,report


def build(w):
    seal=w/'matrixSeal92.json'
    assert digest(seal)==SEAL
    frozen=json.loads(seal.read_bytes())
    assert frozen['frozen']==CHOICE and frozen['protocol']==PLAN and frozen['index']==INDEX['select']
    same=[]
    for k,rule in frozen['rules'].items():
        assert (rule['lam'] is None)==all(v['deviation']==0 for v in rule['models'])
        if rule['lam'] is None:
            same.append(dict(b2='b2-two',b3='b3-three')[k])
    inputs={}
    extra={}
    for part in MACHINES:
        inputs[part],extra[part]=validate(w,part)
    out=analyze(inputs,same)
    out.update(decision=decision(out),detail=extra,sources=SOURCES,seal=SEAL,terms=TERMS,laws=LAWS,
               tasks=TASKS,policies=POLICIES,code=digest(Path(__file__)),protocol=PLAN)
    return out


if __name__=='__main__':
    w=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    out=build(w)
    print(receipt(w/'matrixResult92.json',out),out['critical'],out['active'],out['decision'])
    for k,v in out['items'].items():
        if 'mass-' not in k:
            print(k,*(round(x,6) for x in [v['pp'],*v['joint']]))
