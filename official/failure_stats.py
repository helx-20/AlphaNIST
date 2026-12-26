"""Independent reset-law arms. Comparisons share full two-card batches within each arm."""
import numpy as np
from failure_means import FIELDS,CLASSES

LAWS=('ten','slot')
RULES=('U','N','I','M')
COMPARISONS=((1,0),(2,1),(3,1),(3,2),(3,0))
AXES=('failure','variance','raw','adam')
ENERGIES=('raw','adam','centered','scaled')
SEED=8126101
REPS=10000
CHUNKS=1  # FAILURE_OPT_CN: only the opening 96 two-card batches per proposal.
SIZE=96
SHAPES=((3,13),(3,4),(9,),(4,),(14,),(5,))
WIDTH=sum(int(np.prod(s)) for s in SHAPES)
BINARY=('anti_steps','anti_gain','iid_steps','iid_gain','only_A','only_B','only_C','anti_incidence','iid_incidence')


def split(x):
    assert x.ndim==2 and x.shape[1]==WIDTH and np.isfinite(x).all()
    a=0
    for shape in SHAPES:
        b=a+int(np.prod(shape))
        yield x[:,a:b].reshape((len(x),*shape))
        a=b


def data(observed,mirror):
    """Assemble the rows and verify the denominator for every empirical increment."""
    assert tuple(observed['labels'])==CLASSES and tuple(observed['fields'])==FIELDS
    assert tuple(observed['columns'])==BINARY
    assert observed['pool_fields']==['n','steps','w','w2']
    assert observed['uniform_fields']==['step','mass','fails','squared']
    n=len(observed['rows'])
    assert n==mirror['count'] and len(mirror['records'])==2*n
    x=[]
    for b in observed['rows']:
        assert b['overlap']>=0
        x.append(np.concatenate([np.asarray(b[k]).ravel() for k in ('counts','pool','binary','uniform')]))
    mat=np.column_stack((x,mirror['measure'],mirror['uniform'])).astype(np.float64)
    a,p,g,u,m,r=split(mat)
    assert (a[:,:,:11]>=0).all() and (p>=0).all() and (g>=0).all() and (u>=0).all()
    np.testing.assert_allclose(a.sum(1)[:,[0,1,11,12]],m[:,:4],atol=1.e-6,rtol=1.e-10)
    np.testing.assert_array_equal(p[:,:,0].sum(1),m[:,4])
    np.testing.assert_array_equal(g[:,[0,2]],m[:,[5,8]])
    np.testing.assert_allclose(g[:,1],(g[:,4]+g[:,5])/4,atol=1.e-10,rtol=1.e-12)
    np.testing.assert_allclose(g[:,1]-g[:,3],(g[:,4]+g[:,5]-2*g[:,6])/8,atol=1.e-10,rtol=1.e-12)
    np.testing.assert_allclose(u[:,:2],r[:,[0,3]],rtol=1.e-12)
    for i,b in enumerate(observed['rows']):
        l,h=mirror['records'][2*i:2*i+2]
        assert l['rank']==0 and h['rank']==1 and b['index']==l['index']==h['index']
        assert int(m[i,0])==l['reference']+h['reference'] and int(m[i,4])==l['new']+h['new']
        assert max(g[i,7:])*2<=l['union']+h['union']
    cross=observed['cross']
    count=a[:,:,0].sum(1)
    assert count.sum()==cross['roots'] and cross['blocks']==n
    assert int(count.sum()**2-count@count)==cross['denominator']>0
    np.testing.assert_allclose(a[:,:,3].sum(0),cross['weighted_steps'],rtol=1.e-10)
    q=np.asarray(cross['mean'])
    assert q.shape==(2,2,3,3) and np.isfinite(q).all()
    np.testing.assert_allclose(q,(np.asarray(cross['full'])-cross['diagonal'])/cross['denominator'],
                               atol=1.e-13,rtol=1.e-11)
    np.testing.assert_allclose(q,q.swapaxes(2,3),atol=1.e-10,rtol=1.e-10)
    return mat


def binary(base,g,number,u=None):
    """All estimates have a common weighted failure mean within one table."""
    assert base.shape==(len(number),3,4) and g.shape==(len(number),9)
    den=base[:,:,0].sum(1)
    n,t,s,v=base[:,1:].sum(1).T
    assert (number>0.).all() and (den>0.).all()
    mu=s/den
    c=base[:,:,1].sum(1)/den
    fail=n/den
    moment=v/den
    delta=g/number[:,None]
    inc=delta[:,[8,7]]
    cost=delta[:,[2,0]]
    gain=delta[:,[3,1]]
    # N,I,M. Add U only for the separate ordinary-reference estimates.
    c=np.column_stack((c,c[:,None]+cost))
    r=np.column_stack((fail,fail[:,None]+inc))
    q=np.column_stack((moment,moment[:,None]-gain))
    if u is not None:
        c=np.column_stack((u[:,0]/den,c))
        r=np.column_stack((u[:,2]/den,r))
        q=np.column_stack((u[:,3]/den,q))
    mu=mu[:,None]
    assert (mu>0).all() and (c>0).all() and (r>0).all() and (q>mu**2).all()
    cv=q-mu**2
    ess=mu**2/(r*q)
    affected=1.e4*r/c
    effective=1.e4*mu**2/(c*q)
    np.testing.assert_allclose(affected*ess,effective,rtol=1.e-12)
    np.testing.assert_allclose(cv,q-mu**2/r+(1-r)*mu**2/r,rtol=1.e-12)
    return dict(mu=mu,c=c,positive=r,square=q,conditional_mean=mu/r,ess_fraction=ess,
                positive_rate=affected,ess_rate=effective,within_share=(q-mu**2/r)/cv,
                failure=c*q,variance=c*cv)


def values(x):
    a,p,g,u,m,h=split(x)
    n=m[:,0]
    count=m[:,4]
    base=binary(a[:,:,[0,1,2,4]],g,count,u)
    cost=base['c']
    # Uniform moments are already transported by 1/u. Candidate savings have their own denominator.
    grad=m[:,2:4]/n[:,None]
    raw=np.stack((h[:,1:3]/n[:,None],grad,grad-m[:,9:11]/count[:,None],
                  grad-m[:,6:8]/count[:,None]),1)
    target=np.concatenate((base['failure'][:,:,None],base['variance'][:,:,None],
                           raw*cost[:,:,None]),2)
    assert target.shape==(len(x),4,4) and (target>0).all() and np.isfinite(target).all()
    sums=a.sum(1)[:,9:13]
    assert (sums>0.).all()
    success=a[:,0,9:13]/sums
    contrasts=np.stack([(target[:,i]-target[:,j])/target[:,0] for i,j in COMPARISONS],1)
    return success,contrasts,target


def comparisons(tables):
    assert len(tables)==2 and tables[0].shape==tables[1].shape
    a,b=[values(x) for x in tables]
    successes=np.stack((a[0],b[0]),1)
    pairs=np.stack((a[1],b[1]),1)
    between=b[2][:,1:]/a[2][:,1:]-1.
    return [v.reshape(len(tables[0]),-1) for v in (successes,pairs,between)]


def names():
    return ([t+':'+s for t in LAWS for s in ENERGIES],
            [t+':'+RULES[i]+'-'+RULES[j]+':'+s for t in LAWS for i,j in COMPARISONS for s in AXES],
            [r+':'+s for r in RULES[1:] for s in AXES])


def band(keys,val,draw):
    assert val.shape==(1,len(keys)) and draw.shape[1:]==(len(keys),)
    assert len(set(keys))==len(keys) and np.isfinite(draw).all() and np.isfinite(val).all()
    se=draw.std(0,ddof=1)
    assert (se>0.).all()
    crit=float(np.quantile(np.max(np.abs((draw-val)/se),1),.95))
    assert 0.<crit<np.inf
    rows={}
    for k,v,s in zip(keys,val[0],se,strict=True):
        h=crit*s
        rows[k]=dict(value=v,se=s,joint=[v-h,v+h])
    return dict(family=len(keys),critical=crit,rows=rows)


def inference(ten,slot,*,reps=REPS,size=SIZE):
    r=np.random.default_rng(SEED)
    raw=[]
    summary=[]
    for x in [ten,slot]:
        assert x.shape==(CHUNKS*size,WIDTH)
        raw.append(x.sum(0,keepdims=True))
        m=np.zeros((reps,WIDTH))
        for block in np.split(x,CHUNKS):
            for i in range(0,reps,128):
                ids=r.integers(0,size,(min(reps-i,128),size))
                m[i:i+len(ids)]+=block[ids].sum(1)
        summary.append(m)
    families=[band(k,v,y) for k,v,y in zip(names(),comparisons(raw),comparisons(summary),strict=True)]
    assert [v['family'] for v in families]==[8,40,12]
    return dict(seed=SEED,reps=reps,success=families[0],within=families[1],across=families[2])
