"""One fitting block of 96 batches. Keep the remaining two blocks paired in all contrasts."""
import numpy as np
from stop_bound import optimistic
from stop_policy import fit,execute

CAPS=('16','32')
AXES=('raw','adam')
REFS=('full','fixed','none')
SEED=8025127
FIT=96
TEST=192
WIDTH=5+2*3*3


def pack(inputs,dynamic,full,fixed):
    """Leading columns are N_ref, sum(T), sum(V_raw), sum(V_adam), N_pool."""
    modes=np.stack((dynamic,full,fixed),2)
    assert modes.shape==(len(inputs),2,3,3)
    return np.column_stack((inputs[:,:5],modes.reshape(len(inputs),18)))


def costs(rows):
    assert rows.ndim==2 and rows.shape[1]==WIDTH
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        v=rows[:,1:4]/rows[:,:1]
        f=rows[:,5:].reshape(-1,2,3,3)/rows[:,4,None,None,None]
        no=v[:,:1]*v[:,1:]
        p=v[:,None,None,0]+f[...,0]
        q=v[:,None,None,1:]-f[...,1:]
        j=p[...,None]*q
        diff=np.concatenate([j[:,:,:1]-j[:,:,1:],j[:,:,:1]-no[:,None,None]],axis=2)
        rel=diff/no[:,None,None]
    ok=(rows[:,[0,4]]>0.).all(1)&(v>0.).all(1)&(f[...,0]>=0).all((1,2))
    ok&=(q>0.).all((1,2,3))&np.isfinite(rel).all((1,2,3))&(no>0.).all(1)&np.isfinite(j).all((1,2,3))
    return rel,no,j,ok


def weights(reps):
    gen=np.random.default_rng(SEED)
    mark=gen.integers(0,FIT,size=(reps,2,FIT))+np.array([0,FIT])[None,:,None]
    counts=np.zeros((reps,TEST),int)
    np.add.at(counts,(np.arange(reps)[:,None,None],mark),1)
    assert (counts.reshape(reps,2,FIT).sum(2)==FIT).all()
    return counts


def inference(rows,equality,reps=10000):
    assert rows.shape==(TEST,WIDTH) and np.isfinite(rows).all() and reps>=2
    assert equality.shape==(2,3,2) and equality.dtype==bool
    report=dict(valid=False,seed=SEED,reps=reps,family=12,identical=equality.tolist(),passed=[])
    p,no,j,ok=costs(rows.sum(0,keepdims=True))
    if not ok.all():
        return dict(report,reason='invalid empirical cost')
    report.update(unsplit=no[0].tolist(),costs=j[0].tolist())
    sample,_,_,ok=costs(weights(reps)@rows)
    if not ok.all():
        return dict(report,reason='invalid bootstrap cost')
    pt=p[0]
    sd=sample.std(0,ddof=1)
    np.testing.assert_allclose(sample[:,equality],0.,atol=1.e-13)
    np.testing.assert_allclose(pt[equality],0.,atol=1.e-13)
    active=~equality
    if (sd[active]<=np.finfo(float).eps*np.maximum(1.,np.abs(pt[active]))).any() or not np.isfinite(sd).all():
        return dict(report,reason='degenerate contrast')
    sd[equality]=pt[equality]=0.
    crit=0.
    if active.any():
        student=np.abs(sample[:,active]-pt[active])/sd[active]
        crit=float(np.quantile(student.max(1),.95))
        if not np.isfinite(crit):
            return dict(report,reason='nonfinite critical value')
    def entry(h):
        mean,s=map(float,(pt[h],sd[h]))
        return dict(value=mean,se=s,joint=[mean-crit*s,mean+crit*s],same=bool(equality[h]))
    vals={cap:{name:{axis:entry((u,v,b)) for b,axis in enumerate(AXES)}
                    for v,name in enumerate(REFS)} for u,cap in enumerate(CAPS)}
    passed=[cap for cap in CAPS if all(row['raw']['joint'][1]<0. and row['adam']['joint'][0]<=0.
                                      for row in vals[cap].values())]
    return dict(report,valid=True,critical=crit,rows=vals,passed=passed)


def factors(rec,full):
    nref,T,V,W,n=rec[:5]
    assert min(nref,n,T,V,W)>0.
    p=T/nref+full[0]/n
    q=rec[2:4]/nref-full[1:]/n
    assert (q>0.).all() and p>0.
    return p,q,n


def price_edge(rec,full,edges):
    p,q,n=factors(rec,full)
    a=rec[1]/rec[0]+edges[:,0]/n
    b=rec[2]/rec[0]-edges[:,1]/n
    assert (a>0.).all() and (b>0.).all()
    value=a*b
    return float(q[0]/p),int(value.argmin()),value.tolist()


def assess(z,rec,full,edges):
    index,x,live,s,r,y=(z[k] for k in ('index','x','alive','s','r','full'))
    assert (index>=0).all() and (index<FIT+TEST).all() and (np.diff(index)>=0).all()
    a=index<FIT
    b=~a
    price,e,fixed_cost=price_edge(rec[:FIT].sum(0),full[:FIT].sum(0),edges[:FIT].sum(0))
    model=fit(x[a],live[a],s[a],r[a,:,0],price)
    select,history=execute(model,x[b],live[b])
    # Further changes to live counts cannot retroactively affect prior decisions.
    for k in (0,1):
        later=live[b].copy()
        later[:,k+1:]=0
        alt,record=execute(model,x[b],later)
        np.testing.assert_array_equal(record[:k+1],history[:k+1])
        np.testing.assert_array_equal(np.minimum(alt,k+1),np.minimum(select,k+1))
    opt=np.concatenate((s[b,:,None],r[b]),axis=2)
    opt=np.concatenate((opt,np.zeros((len(opt),1,3))),axis=1)
    choices=y[b,None,:]-opt
    values=choices[np.arange(len(select)),select]
    out=np.zeros((TEST,3))
    np.add.at(out,index[b]-FIT,values)
    same=np.zeros((3,2),bool)
    for v,w in enumerate((choices[:,3],choices[:,e],np.zeros_like(values))):
        same[v]=np.all(values[:,0]==w[:,0])&np.all(values[:,1:]==w[:,1:],axis=0)
    p,q,n=factors(rec[FIT:].sum(0),full[FIT:].sum(0))
    bound={}
    for i,axis in enumerate(AXES):
        s0=opt[:,::-1,0]
        r0=opt[:,::-1,i+1]
        answer=optimistic(p,q[i],n,s0,r0)
        candidates=[(p-s0[:,k].sum()/n)*(q[i]+r0[:,k].sum()/n) for k in range(4)]
        diff=choices[:,3]-values
        candidates.append((p-diff[:,0].sum()/n)*(q[i]+diff[:,1+i].sum()/n))
        assert answer['cost']<=min(candidates)*(1.+1.e-10)
        answer['all_costs']=candidates
        bound[axis]=answer
    desc=dict(train=int(a.sum()),test=int(b.sum()),fixed=int(e+1),train_cost=fixed_cost,
              model=model,flow=history.tolist(),hindsight=bound)
    return out,same,desc


def evaluate(base,items,reps=10000):
    a=np.asarray(base['measure'])
    assert a.shape==(FIT+TEST,17) and np.isfinite(a).all()
    full=a[:,11:17].reshape(-1,2,3)
    edges=np.asarray(base['edge_rows']).reshape(-1,2,3,3)
    assert edges.shape==(FIT+TEST,2,3,3)
    selected=[]
    same=[]
    rows=[]
    detail={}
    for i,c in enumerate(CAPS):
        out,equal,d=assess(items[c],a,full[:,i],edges[:,i])
        rows.append(out)
        same.append(equal)
        selected.append(edges[FIT:,i,d['fixed']-1])
        detail[c]=d
    mat=pack(a[FIT:],np.stack(rows,1),full[FIT:],np.stack(selected,1))
    ans=inference(mat,np.array(same),reps)
    if ans['valid']:
        for i,c in enumerate(CAPS):
            for b,key in enumerate(AXES):
                costs0=detail[c]['hindsight'][key]['all_costs']
                np.testing.assert_allclose([costs0[-1],costs0[0],costs0[4-detail[c]['fixed']]],
                                           np.asarray(ans['costs'])[i,:,b],rtol=1.e-10)
    return dict(detail=detail,totals=mat.tolist(),stats=ans)
