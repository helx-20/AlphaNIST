"""Analyze independent third paths using only a scalar multiplier fitted on a disjoint block."""
import numpy as np

CAP=(1,2,4,8,16,32)
AXES=('raw','adam')
TESTS=tuple('k'+str(k) for k in CAP)+('ab','chosen','equal','weight')
FIELDS=9
WIDTH=14+FIELDS*len(CAP)
SEED=7625463
REPS=10000


def selection(lane,rate,fresh):
    """Only pre-action data enter this ranking, including the stable lane tie-break."""
    n=len(rate)
    assert rate.shape==lane.shape==(n,) and np.isfinite(rate).all() and (rate>0.).all()
    assert len(set(lane.tolist()))==n and n<=min(32,fresh//2)
    order=np.lexsort((lane,-rate))
    return [order[:k] for k in CAP]


def totals(lane,rate,fresh,t,g):
    n=len(lane)
    assert t.shape==(n,3) and g.shape==(n,3,2)
    assert (t>0.).all() and np.isfinite(g).all()
    out=[]
    for ids in selection(lane,rate,fresh):
        j=len(ids)
        assert n+j<=min(fresh,64)
        a=g[ids,0].sum(0)
        i=g[ids,1:].sum((0,1))/2.
        out.append(np.r_[j,t[ids,2].sum(),a,i,int(n+j>fresh//2),int(n+j>32),min(j,min(32,fresh//2)-n)])
    return np.array(out)


def verify(x):
    assert x.ndim==2 and x.shape[1]==WIDTH and np.isfinite(x).all()
    assert (x[:,[0,1,2,3,4]]>0).all()
    p=x[:,14:].reshape(len(x),len(CAP),FIELDS)
    assert (p[:,:,[0,1,6,7,8]]>=0.).all() and (p[:,:,8]<=p[:,:,0]).all()
    assert ((p[:,:,1]>=p[:,:,0])&(p[:,:,1]<=350.*p[:,:,0])).all()
    assert (np.diff(p[:,:,[0,1,6,7,8]],axis=1)>=0.).all()
    # Every selected pair has a third path recorded, so the last rule is exhaustive.
    np.testing.assert_array_equal((x[:,5]+p[:,-1,1])/2.,x[:,8])
    np.testing.assert_allclose(p[:,-1,2:4],x[:,6:8],rtol=2.e-12,atol=1.e-7)
    np.testing.assert_allclose(p[:,-1,4:6],x[:,9:11],rtol=2.e-12,atol=1.e-7)
    return p


def extra(a,i,s):
    return s*(2.*(2.*i-a)-s*(4.*i-a))


def optimum(a,i):
    assert np.isfinite([a,i]).all()
    u=2.*i-a
    h=4.*i-a
    options=[0.,.5]
    if 0.<u<.5*h:
        options.append(u/h)
    return float(min(options,key=lambda s:(-extra(a,i,s),s)))


def normal(x):
    p=verify(x)
    n=x[:,0:1]
    m=x[:,4:5]
    c=x[:,1:2]/n
    v=x[:,2:4]/n
    d=x[:,5:6]/m
    g=x[:,6:8]/m
    assert (d>=0.).all() and (v-g>0.).all()
    return p/m[:,:,None],c*v,c+d,v-g


def price(block,base,l,r,s):
    assert 0.<=s<=.5
    d=block[:,1:2]*float(s>0.)
    g=extra(block[:,2:4],block[:,4:6],s)
    assert (r-g>0.).all()
    delta=((l+d)*(r-g)-l*r)/base
    threshold=r*d/(l+d)
    np.testing.assert_allclose(delta,(threshold-g)*(l+d)/base,atol=1.e-12,rtol=1.e-12)
    return delta,g,threshold,d


def fit(x):
    assert x.shape==(96,WIDTH)
    p,b,l,r=normal(x.sum(0,keepdims=True))
    rows=[]
    for i,k in enumerate(CAP):
        a,ind=p[0,i,2],p[0,i,4]
        s=optimum(a,ind)
        val=price(p[:,i],b,l,r,s)[0][0]
        rows.append(dict(k=k,s=s,delta=val.tolist(),a=float(a),independent=float(ind)))
    choice=min([dict(k=0,s=0.,delta=[0.,0.]),*rows],key=lambda q:(q['delta'][0],q['k']))
    return dict(grid=rows,choice=choice)


def values(x,policy):
    p,b,l,r=normal(x)
    ab=l*r/b-1.
    grid=policy['grid']
    assert [t['k'] for t in grid]==list(CAP)
    out=[price(p[:,i],b,l,r,t['s'])[0] for i,t in enumerate(grid)]
    pick=policy['choice']
    if pick['k']:
        h=CAP.index(pick['k'])
        assert pick==grid[h] and 0.<pick['s']<=.5
        delta=out[h]
        weight=delta-price(p[:,h],b,l,r,1./3.)[0]
    else:
        assert pick['s']==0.
        delta=weight=np.zeros_like(ab)
    equal=price(p[:,-1],b,l,r,1./3.)[0]
    return np.stack([*out,ab,ab+delta,equal,weight],1)


def describe(x,policy):
    total=x.sum(0,keepdims=True)
    record=verify(total)[0]
    p,b,l,r=normal(total)
    detail=[]
    for i,t in enumerate(policy['grid']):
        a=record[i]
        delta,g,need,d=price(p[:,i],b,l,r,t['s'])
        flag=int(t['s']>0.)
        detail.append(dict(k=t['k'],s=t['s'],added=int(a[0])*flag,steps=int(a[1])*flag,
                           half=int(a[6])*flag,cap=int(a[7])*flag,available=int(a[8])*flag,
                           change=delta[0].tolist(),d=float(d[0,0]),gain=g[0].tolist(),break_even=need[0].tolist()))
    return dict(ref=int(total[0,0]),candidate=int(total[0,4]),forks=int(record[-1,0]),ticks=len(x)*16,
                L=float(l[0,0]),R=r[0].tolist(),base=b[0].tolist(),detail=detail)


def audit(x,policy):
    assert x.shape==(192,WIDTH)
    verify(x)
    rng=np.random.default_rng(SEED)
    pool=np.zeros((REPS,WIDTH))
    for rows in np.split(x,2):
        pool+=rng.multinomial(96,np.full(96,1./96),size=REPS)@rows
    theta=values(x.sum(0,keepdims=True),policy)[0]
    sim=values(pool,policy)
    assert sim.shape==(REPS,len(TESTS),2) and np.isfinite(sim).all()
    se=sim.std(0,ddof=1)
    active=se>1.e-14
    k=None
    if active.any():
        k=float(np.quantile(np.abs((sim[:,active]-theta[active])/se[active]).max(1),.95))
    results={}
    for i,name in enumerate(TESTS):
        results[name]={}
        for j,axis in enumerate(AXES):
            v,s=map(float,(theta[i,j],se[i,j]))
            ci=[v-k*s,v+k*s] if active[i,j] else None
            results[name][axis]=dict(value=v,se=s,joint=ci)
    def ok(name):
        raw,adam=[results[name][a]['joint'] for a in AXES]
        return raw is not None and adam is not None and raw[1]<0. and adam[0]<=0.
    chosen=policy['choice']['k']
    passed=bool(chosen and ok('k'+str(chosen)) and ok('chosen'))
    return dict(values=results,passed=passed,seed=SEED,reps=REPS,defined=int(active.sum()),
                critical=k,family=theta.size,details=describe(x,policy))
