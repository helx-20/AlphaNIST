"""Recompute the fit/holdout split, deployment, oracle and family by elementary operations."""
from copy import deepcopy
import numpy as np
from stop_policy import features
from stop_extract import live_counts,concatenate
from stop_stats import evaluate,costs,inference,weights,SEED,price_edge


def example(no_future=False):
    g=np.random.default_rng(12345)
    m=288
    y=np.zeros((m,17))
    y[:,0]=g.integers(65,90,m)
    y[:,1:4]=np.column_stack((g.integers(45,75,m),g.uniform(800,1200,m),g.uniform(100,150,m)))*y[:,:1]
    y[:,4]=g.integers(290,420,m)
    b=np.zeros((m,2,3,3))
    groups=[]
    n=2*m*11
    use=np.column_stack([g.random(n)<.65,g.random(n)<.93])
    delay=g.choice([8,16,24,32],n)
    age=g.integers(8,129,n)
    dist=g.integers(4,160,(n,2))
    # Exact edge endings included.
    dist[0]=[delay[0],delay[0]]
    dist[1]=[delay[1]+32,delay[1]+33]
    if no_future:
        dist=np.minimum(dist,delay[:,None])
    alive=live_counts(dist,delay)
    assert list(alive[0])==[0,0,0]
    if not no_future:
        assert list(alive[1])==[2,1,0]
    length=g.uniform(19.,80.,n)
    hint=g.uniform(1.,2.,n)
    x=features(g.uniform(.2,1.8,n),age,delay,hint*110.*length,length)
    s=np.maximum(dist[:,None,:]-delay[:,None,None]-32*np.arange(3)[None,:,None],0.).mean(2)
    r=s[:,:,None]*g.uniform(.5,1.5,(n,3,2))*hint[:,None,None]*np.array([12.,1.55])
    r[0]=0.
    full=np.column_stack([dist.mean(1),g.uniform(500,1500,n),g.uniform(50,150,n)])
    for k in range(m*2):
        sl=slice(k*11,k*11+11)
        groups.append(tuple(v[sl] for v in (use,x,alive,s,r,full)))
        for j in range(2):
            keep=use[sl,j]
            y[k//2,11+j*3:14+j*3]+=full[sl][keep].sum(0)
            savings=np.concatenate([s[sl,:,None],r[sl]],2)
            b[k//2,j]+=(full[sl,None,:]-savings)[keep].sum(0)
    counts=use.sum(0)
    arms=['cap4','cap8','cap16','cap32']
    a=dict(measure=y.tolist(),edge_rows=b.reshape(m,-1).tolist(),arms=arms,
           detail=dict(union=n,schedules={f'cap{c}':dict(n=counts[i]) for i,c in enumerate((16,32))}),
           release={str(c):dict(full=dict(n=counts[i])) for i,c in enumerate((16,32))})
    return a,concatenate(groups,a)


def verify():
    a,z=example()
    report=evaluate(a,z,250)
    h=report['stats']
    assert h['valid'] and h['family']==12
    rows=np.array(report['totals'])
    eq=np.asarray(h['identical'])
    assert not eq.any()
    assert np.array_equal(weights(250)[0],np.bincount(
        np.random.default_rng(SEED).integers(0,96,(2,96)).ravel()+np.repeat([0,96],96),minlength=192))
    def plain(m):
        v=m[:,1:4].sum(0)/m[:,0].sum()
        no=v[0]*v[1:]
        raw=m[:,5:].sum(0).reshape(2,3,3)/m[:,4].sum()
        J=(v[0]+raw[:,:,:1])*(v[1:]-raw[:,:,1:])
        return np.stack([(J[:,0]-c)/no for c in (J[:,1],J[:,2],no)],1)
    p=plain(rows)
    sample=np.array([plain(np.repeat(rows,w,axis=0)) for w in weights(250)])
    t=np.abs(sample-p)/sample.std(0,ddof=1)
    crit=np.quantile(t.max((1,2,3)),.95)
    np.testing.assert_allclose(crit,h['critical'],rtol=1.e-10)
    for u,c in enumerate(('16','32')):
        d=report['detail'][c]
        assert d['fixed']==np.argmin(d['train_cost'])+1
        for i,name in enumerate(('full','fixed','none')):
            for j,axis in enumerate(('raw','adam')):
                row=h['rows'][c][name][axis]
                np.testing.assert_allclose([p[u,i,j],sample[:,u,i,j].std(ddof=1)],
                                           [row['value'],row['se']],atol=1.e-13)
    # Modify the held-out scale without letting this affect the training loss or chosen comparator.
    a1=deepcopy(a)
    for v in a1['measure'][96:]:
        v[2]*=2.
    out=evaluate(a1,z,40)
    for c,d in report['detail'].items():
        assert all(out['detail'][c][k]==d[k] for k in ('model','fixed','flow','train_cost'))
    # Negative factors and constant, nonidentical contrasts must be rejected.
    fake=rows.copy()
    fake[:,0]=0
    assert not inference(fake,eq,20)['valid']
    assert not inference(np.repeat(rows[:1],192,axis=0),eq,50)['valid']
    a2,z2=example(True)
    trivial=evaluate(a2,z2,250)
    assert trivial['stats']['valid'] and not trivial['stats']['passed']
    assert np.array(trivial['stats']['identical'])[:,:2].all()
    for c,d in trivial['detail'].items():
        assert d['fixed']==1 and d['flow'][0][1]==d['test']
        assert np.array(d['flow'])[1:].sum()==0
    print('Chronological split, both holdout strata, 12 contrasts, exact ties and invalid denominators OK')


if __name__=='__main__':
    verify()
